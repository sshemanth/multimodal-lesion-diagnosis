import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from isic_milk10k.constants import CLASS_NAMES
from isic_milk10k.data.dataset import Milk10kDataset
from isic_milk10k.data.transforms import get_valid_transforms
from isic_milk10k.models.fusion_model import DualImageMetadataModel


def strip_module_prefix(state):
    if isinstance(state, dict) and any(str(k).startswith("module.") for k in state.keys()):
        return {str(k).replace("module.", "", 1): v for k, v in state.items()}
    return state


def load_state_dict_from_checkpoint(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        state = (
            ckpt.get("model_state_dict")
            or ckpt.get("state_dict")
            or ckpt.get("model")
            or ckpt
        )
    else:
        state = ckpt
    return strip_module_prefix(state)


def infer_metadata_dim(manifest_path, schema_path, image_size, data_root):
    ds = Milk10kDataset(
        manifest_path=str(manifest_path),
        metadata_schema_path=str(schema_path),
        image_size=image_size,
        transforms=get_valid_transforms(image_size),
        require_targets=False,
        data_root=data_root,
    )
    item = ds[0]
    return int(item["metadata"].shape[0])


def load_model(cfg, ckpt_path, metadata_dim, device):
    model_cfg = cfg["model"]

    model = DualImageMetadataModel(
        backbone=model_cfg["backbone"],
        num_classes=len(CLASS_NAMES),
        metadata_dim=metadata_dim,
        metadata_hidden_dim=model_cfg.get("metadata_hidden_dim", 256),
        dropout=model_cfg.get("dropout", 0.0),
        pretrained=False,
    )

    state = load_state_dict_from_checkpoint(ckpt_path)
    missing, unexpected = model.load_state_dict(state, strict=False)

    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Missing keys: {len(missing)} | Unexpected keys: {len(unexpected)}")

    model.to(device)
    model.eval()
    return model


def make_tta_batches(clinical, dermoscopy, tta):
    batches = [(clinical, dermoscopy)]

    if tta >= 2:
        batches.append((clinical.flip(-1), dermoscopy.flip(-1)))  # horizontal
    if tta >= 3:
        batches.append((clinical.flip(-2), dermoscopy.flip(-2)))  # vertical
    if tta >= 4:
        batches.append((clinical.flip((-1, -2)), dermoscopy.flip((-1, -2))))  # h+v

    return batches[:tta]


@torch.no_grad()
def predict_loader(model, loader, device, tta):
    all_probs = []
    all_lesions = []

    for batch in loader:
        clinical = batch["clinical_image"].to(device, non_blocking=True)
        dermoscopy = batch["dermoscopy_image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)

        probs_sum = None
        tta_batches = make_tta_batches(clinical, dermoscopy, tta)

        for c_img, d_img in tta_batches:
            logits = model(c_img, d_img, metadata)
            probs = torch.sigmoid(logits)

            if probs_sum is None:
                probs_sum = probs
            else:
                probs_sum = probs_sum + probs

        probs = (probs_sum / len(tta_batches)).detach().cpu().numpy()

        all_probs.append(probs)
        all_lesions.extend([str(x) for x in batch["lesion"]])

    return np.vstack(all_probs), all_lesions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--tta", type=int, default=4)
    args = ap.parse_args()

    with open(args.train_config, "r") as f:
        cfg = yaml.safe_load(f)

    image_size = int(cfg.get("data", {}).get("image_size", 384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Image size:", image_size)
    print("TTA:", args.tta)

    manifest_path = Path(args.manifest)
    schema_path = Path(args.schema)
    checkpoint_dir = Path(args.checkpoint_dir)

    df = pd.read_csv(manifest_path)

    if "lesion" not in df.columns:
        if "lesion_id" in df.columns:
            df["lesion"] = df["lesion_id"].astype(str)
        else:
            raise ValueError("Test manifest must contain lesion or lesion_id column.")

    if "lesion_id" not in df.columns:
        df["lesion_id"] = df["lesion"].astype(str)

    df["lesion"] = df["lesion"].astype(str)
    df["lesion_id"] = df["lesion_id"].astype(str)

    tmp_manifest = Path(args.output).parent / "_test_manifest_for_prediction.csv"
    tmp_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(tmp_manifest, index=False)

    metadata_dim = infer_metadata_dim(
        manifest_path=tmp_manifest,
        schema_path=schema_path,
        image_size=image_size,
        data_root=args.data_root,
    )
    print("Metadata dim:", metadata_dim)

    ds = Milk10kDataset(
        manifest_path=str(tmp_manifest),
        metadata_schema_path=str(schema_path),
        image_size=image_size,
        transforms=get_valid_transforms(image_size),
        require_targets=False,
        data_root=args.data_root,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    folds = [int(x) for x in str(args.folds).split(",") if str(x).strip() != ""]
    fold_probs = []
    lesions_ref = None

    for fold in folds:
        ckpt_path = checkpoint_dir / f"fold_{fold}" / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for fold {fold}: {ckpt_path}")

        print("\n" + "=" * 80)
        print(f"Predicting test fold {fold}")
        print("=" * 80)

        model = load_model(cfg, ckpt_path, metadata_dim, device)
        probs, lesions = predict_loader(model, loader, device, args.tta)

        if lesions_ref is None:
            lesions_ref = lesions
        else:
            assert lesions == lesions_ref, f"Lesion order mismatch at fold {fold}"

        fold_probs.append(probs)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_probs = np.mean(fold_probs, axis=0)

    out = pd.DataFrame({"lesion_id": lesions_ref})
    for i, c in enumerate(CLASS_NAMES):
        out[c] = mean_probs[:, i].clip(0.0, 1.0)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, float_format="%.8f")

    print("\nSaved:", out_path)
    print("Shape:", out.shape)
    print(out.head().to_string(index=False))
    print("Header:", ",".join(out.columns))


if __name__ == "__main__":
    main()
