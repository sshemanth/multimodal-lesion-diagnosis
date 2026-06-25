import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from isic_milk10k.constants import CLASS_NAMES
from isic_milk10k.data.dataset import Milk10kDataset
from isic_milk10k.models.fusion_model import DualImageMetadataModel
from isic_milk10k.data.transforms import get_valid_transforms



class ResizeOnlyTransform:
    def __init__(self, image_size):
        self.image_size = int(image_size)

    def _to_tensor(self, image):
        if isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            img = Image.fromarray(image).convert("RGB")

        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.array(img).copy()
        tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        return tensor

    def __call__(self, image=None, **kwargs):
        if image is None:
            image = kwargs.get("image")
        return {"image": self._to_tensor(image)}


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
        require_targets=True,
        data_root=data_root,
    )
    item = ds[0]
    metadata_dim = int(item["metadata"].shape[0])
    return metadata_dim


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
    if missing:
        print("First missing keys:", missing[:10])
    if unexpected:
        print("First unexpected keys:", unexpected[:10])

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_fold(model, loader, device):
    all_probs = []
    all_targets = []
    all_lesions = []

    for batch in loader:
        clinical = batch["clinical_image"].to(device, non_blocking=True)
        dermoscopy = batch["dermoscopy_image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)

        logits = model(clinical, dermoscopy, metadata)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        all_probs.append(probs)
        all_targets.append(batch["targets"].detach().cpu().numpy())
        all_lesions.extend([str(x) for x in batch["lesion"]])

    return np.vstack(all_probs), np.vstack(all_targets), all_lesions


def f1_score_binary(y_true, y_pred, eps=1e-9):
    y_true = y_true.astype(np.float32)
    y_pred = y_pred.astype(np.float32)

    tp = float((y_true * y_pred).sum())
    fp = float(((1.0 - y_true) * y_pred).sum())
    fn = float((y_true * (1.0 - y_pred)).sum())

    return (2.0 * tp) / (2.0 * tp + fp + fn + eps)


def print_oof_report(oof):
    f1s = []
    print("\nOOF F1 at threshold 0.5:")
    for c in CLASS_NAMES:
        y_true = oof[f"target_{c}"].values.astype(np.float32)
        y_pred = (oof[c].values.astype(np.float32) >= 0.5).astype(np.float32)
        f1 = f1_score_binary(y_true, y_pred)
        f1s.append(f1)
        print(f"{c:8s} {f1:.6f}")

    print(f"\nMacro F1: {float(np.mean(f1s)):.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    with open(args.train_config, "r") as f:
        cfg = yaml.safe_load(f)

    image_size = int(cfg.get("data", {}).get("image_size", 384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Image size:", image_size)

    manifest_path = Path(args.manifest)
    schema_path = Path(args.schema)
    checkpoint_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_csv(manifest_path)

    if "fold" not in full_df.columns:
        raise ValueError(f"Manifest has no fold column: {manifest_path}")

    if "lesion" not in full_df.columns:
        if "lesion_id" in full_df.columns:
            full_df["lesion"] = full_df["lesion_id"].astype(str)
        else:
            raise ValueError("Manifest must contain lesion or lesion_id column.")

    if "lesion_id" not in full_df.columns:
        full_df["lesion_id"] = full_df["lesion"].astype(str)

    requested_folds = [int(x) for x in str(args.folds).split(",") if str(x).strip() != ""]
    available_folds = sorted(int(x) for x in full_df["fold"].dropna().unique())
    folds = [f for f in requested_folds if f in available_folds]

    print("Requested folds:", requested_folds)
    print("Available folds:", available_folds)
    print("Using folds:", folds)

    if not folds:
        raise RuntimeError("No requested folds found in manifest.")

    metadata_dim = infer_metadata_dim(
        manifest_path=manifest_path,
        schema_path=schema_path,
        image_size=image_size,
        data_root=args.data_root,
    )
    print("Metadata dim:", metadata_dim)

    rows = []

    for fold in folds:
        ckpt_path = checkpoint_dir / f"fold_{fold}" / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for fold {fold}: {ckpt_path}")

        print("\n" + "=" * 80)
        print(f"Predicting OOF fold {fold}")
        print("=" * 80)

        fold_df = full_df[full_df["fold"].astype(int) == fold].copy()
        fold_df = fold_df.sort_values("lesion").reset_index(drop=True)

        tmp_manifest = out_dir / f"_fold{fold}_val_manifest.csv"
        fold_df.to_csv(tmp_manifest, index=False)

        ds = Milk10kDataset(
            manifest_path=str(tmp_manifest),
            metadata_schema_path=str(schema_path),
            image_size=image_size,
            transforms=get_valid_transforms(image_size),
            require_targets=True,
            data_root=args.data_root,
        )

        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        model = load_model(cfg, ckpt_path, metadata_dim, device)
        probs, targets, lesions = predict_fold(model, loader, device)

        fold_out = pd.DataFrame({
            "lesion": lesions,
            "lesion_id": lesions,
            "fold": fold,
        })

        for i, c in enumerate(CLASS_NAMES):
            fold_out[c] = probs[:, i]
            fold_out[f"target_{c}"] = targets[:, i]

        rows.append(fold_out)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof = pd.concat(rows, axis=0, ignore_index=True)
    oof = oof.sort_values(["fold", "lesion"]).reset_index(drop=True)

    out_path = out_dir / "oof_predictions.csv"
    oof.to_csv(out_path, index=False, float_format="%.8f")

    print("\nSaved:", out_path)
    print("Shape:", oof.shape)
    print(oof.head().to_string(index=False))

    print_oof_report(oof)


if __name__ == "__main__":
    main()
