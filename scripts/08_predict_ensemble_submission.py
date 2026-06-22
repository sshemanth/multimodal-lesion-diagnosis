import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from isic_milk10k.constants import CLASS_NAMES
from isic_milk10k.data.dataset import Milk10kDataset
from isic_milk10k.data.transforms import get_valid_transforms
from isic_milk10k.models.fusion_model import DualImageMetadataModel


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_model(train_cfg, metadata_dim, device):
    model_cfg = train_cfg["model"]
    data_cfg = train_cfg["data"]

    kwargs = {
        "num_classes": int(data_cfg.get("num_classes", len(CLASS_NAMES))),
        "metadata_dim": int(metadata_dim),
        "metadata_hidden_dim": int(model_cfg.get("metadata_hidden_dim", 128)),
        "dropout": float(model_cfg.get("dropout", 0.3)),
        "pretrained": False,
    }

    # Your model may use backbone_name or backbone depending on current code.
    sig = inspect.signature(DualImageMetadataModel)
    params = sig.parameters

    if "backbone_name" in params:
        kwargs["backbone_name"] = model_cfg["backbone"]
    elif "backbone" in params:
        kwargs["backbone"] = model_cfg["backbone"]

    try:
        model = DualImageMetadataModel(**kwargs)
    except TypeError:
        model = DualImageMetadataModel(
            model_cfg["backbone"],
            kwargs["num_classes"],
            kwargs["metadata_dim"],
            kwargs["metadata_hidden_dim"],
            kwargs["dropout"],
            False,
        )

    return model.to(device)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model"]:
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def strip_module_prefix(state_dict):
    if not isinstance(state_dict, dict):
        return state_dict

    new_state = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        new_state[k] = v
    return new_state


def load_model_from_checkpoint(checkpoint_path, train_cfg, metadata_dim, device):
    model = build_model(train_cfg, metadata_dim, device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = extract_state_dict(checkpoint)
    state_dict = strip_module_prefix(state_dict)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model


def forward_model(model, clinical, dermoscopy, metadata):
    logits = model(clinical, dermoscopy, metadata)
    if isinstance(logits, dict):
        if "logits" in logits:
            logits = logits["logits"]
        else:
            raise RuntimeError(f"Model returned dict without logits key: {logits.keys()}")
    return logits


def predict_one_model(model, loader, device, tta):
    all_probs = []
    all_lesions = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="predict"):
            clinical = batch["clinical_image"].to(device, non_blocking=True)
            dermoscopy = batch["dermoscopy_image"].to(device, non_blocking=True)
            metadata = batch["metadata"].to(device, non_blocking=True)

            images = [(clinical, dermoscopy)]

            if tta >= 2:
                images.append((torch.flip(clinical, dims=[3]), torch.flip(dermoscopy, dims=[3])))  # horizontal
            if tta >= 3:
                images.append((torch.flip(clinical, dims=[2]), torch.flip(dermoscopy, dims=[2])))  # vertical
            if tta >= 4:
                images.append((torch.flip(clinical, dims=[2, 3]), torch.flip(dermoscopy, dims=[2, 3])))

            probs_tta = []
            for clinical_i, dermoscopy_i in images:
                logits = forward_model(model, clinical_i, dermoscopy_i, metadata)
                probs_tta.append(torch.sigmoid(logits).detach().cpu().numpy())

            probs = np.mean(probs_tta, axis=0)

            all_probs.append(probs)
            all_lesions.extend([str(x) for x in batch["lesion"]])

    return all_lesions, np.concatenate(all_probs, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--tta", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = load_yaml(args.train_config)
    image_size = int(train_cfg["data"]["image_size"])

    dataset = Milk10kDataset(
        manifest_path=args.test_manifest,
        metadata_schema_path=args.schema,
        image_size=image_size,
        transforms=get_valid_transforms(image_size),
        require_targets=False,
        data_root=args.data_root,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob("fold_*/best.pt"))

    if len(checkpoints) == 0:
        raise FileNotFoundError(f"No fold_*/best.pt files found in {checkpoint_dir}")

    print("Device:", device)
    print("Test rows:", len(dataset))
    print("Checkpoints:")
    for ckpt in checkpoints:
        print(" -", ckpt)
    print("TTA:", args.tta)

    ensemble_probs = []
    lesion_order = None

    for ckpt in checkpoints:
        print(f"\nLoading checkpoint: {ckpt}")
        model = load_model_from_checkpoint(
            checkpoint_path=ckpt,
            train_cfg=train_cfg,
            metadata_dim=dataset.metadata_dim,
            device=device,
        )

        lesions, probs = predict_one_model(model, loader, device, args.tta)

        if lesion_order is None:
            lesion_order = lesions
        elif lesion_order != lesions:
            raise RuntimeError("Lesion ordering changed between model predictions.")

        ensemble_probs.append(probs)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_probs = np.mean(ensemble_probs, axis=0)
    final_probs = np.clip(final_probs, 0.0, 1.0)

    submission = pd.DataFrame(final_probs, columns=CLASS_NAMES)
    submission.insert(0, "lesion", lesion_order)

    expected_columns = ["lesion"] + CLASS_NAMES
    submission = submission[expected_columns]

    if submission.shape[0] != 479:
        print(f"WARNING: expected 479 rows, got {submission.shape[0]}")

    if submission[CLASS_NAMES].isna().any().any():
        raise RuntimeError("Submission contains NaN values.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)

    print("\nSaved:", out_path)
    print("Shape:", submission.shape)
    print(submission.head())
    print("\nProbability range:")
    print(submission[CLASS_NAMES].min().min(), submission[CLASS_NAMES].max().max())


if __name__ == "__main__":
    main()
