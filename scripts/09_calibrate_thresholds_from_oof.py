import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import f1_score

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
    out = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        out[k] = v
    return out


def load_model(checkpoint_path, train_cfg, metadata_dim, device):
    model = build_model(train_cfg, metadata_dim, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = strip_module_prefix(extract_state_dict(checkpoint))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def forward_model(model, clinical, dermoscopy, metadata):
    logits = model(clinical, dermoscopy, metadata)
    if isinstance(logits, dict):
        logits = logits["logits"]
    return logits


def predict_val(model, loader, device):
    all_probs = []
    all_targets = []
    all_lesions = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="val predict"):
            clinical = batch["clinical_image"].to(device, non_blocking=True)
            dermoscopy = batch["dermoscopy_image"].to(device, non_blocking=True)
            metadata = batch["metadata"].to(device, non_blocking=True)

            logits = forward_model(model, clinical, dermoscopy, metadata)
            probs = torch.sigmoid(logits).cpu().numpy()

            targets = batch["targets"].cpu().numpy()

            all_probs.append(probs)
            all_targets.append(targets)
            all_lesions.extend([str(x) for x in batch["lesion"]])

    return (
        all_lesions,
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_targets, axis=0),
    )


def optimize_thresholds(y_true, y_prob):
    thresholds = {}
    rows = []

    grid = np.linspace(0.01, 0.99, 99)

    for i, cls in enumerate(CLASS_NAMES):
        best_t = 0.5
        best_f1 = -1.0

        for t in grid:
            pred = (y_prob[:, i] >= t).astype(int)
            score = f1_score(y_true[:, i].astype(int), pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)

        thresholds[cls] = best_t
        rows.append({"class": cls, "threshold": best_t, "oof_f1": best_f1})

    macro = np.mean([r["oof_f1"] for r in rows])
    return thresholds, pd.DataFrame(rows), macro


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = load_yaml(args.train_config)
    image_size = int(train_cfg["data"]["image_size"])

    full_df = pd.read_csv(args.manifest)

    if "fold" not in full_df.columns:
        raise RuntimeError(f"No fold column found. Columns: {list(full_df.columns)}")

    oof_probs = []
    oof_targets = []
    oof_lesions = []
    oof_folds = []

    checkpoint_dir = Path(args.checkpoint_dir)

    for fold in sorted(full_df["fold"].dropna().unique()):
        fold = int(fold)
        ckpt = checkpoint_dir / f"fold_{fold}" / "best.pt"

        if not ckpt.exists():
            print(f"Skipping fold {fold}; missing checkpoint: {ckpt}")
            continue

        val_df = full_df[full_df["fold"] == fold].copy()
        val_manifest = output_dir / f"val_fold_{fold}.csv"
        val_df.to_csv(val_manifest, index=False)

        dataset = Milk10kDataset(
            manifest_path=str(val_manifest),
            metadata_schema_path=args.schema,
            image_size=image_size,
            transforms=get_valid_transforms(image_size),
            require_targets=True,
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

        print(f"\nFold {fold}")
        print("Validation rows:", len(dataset))
        print("Checkpoint:", ckpt)

        model = load_model(ckpt, train_cfg, dataset.metadata_dim, device)
        lesions, probs, targets = predict_val(model, loader, device)

        oof_probs.append(probs)
        oof_targets.append(targets)
        oof_lesions.extend(lesions)
        oof_folds.extend([fold] * len(lesions))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    y_prob = np.concatenate(oof_probs, axis=0)
    y_true = np.concatenate(oof_targets, axis=0)

    thresholds, threshold_df, macro = optimize_thresholds(y_true, y_prob)

    oof_df = pd.DataFrame(y_prob, columns=[f"prob_{c}" for c in CLASS_NAMES])
    for i, c in enumerate(CLASS_NAMES):
        oof_df[f"target_{c}"] = y_true[:, i]
    oof_df.insert(0, "fold", oof_folds)
    oof_df.insert(0, "lesion", oof_lesions)

    oof_path = output_dir / "oof_predictions.csv"
    thresholds_path = output_dir / "class_thresholds.csv"

    oof_df.to_csv(oof_path, index=False)
    threshold_df.to_csv(thresholds_path, index=False)

    print("\nOOF macro F1 with optimized class thresholds:", macro)
    print("\nThresholds:")
    print(threshold_df)
    print("\nSaved:", oof_path)
    print("Saved:", thresholds_path)


if __name__ == "__main__":
    main()
