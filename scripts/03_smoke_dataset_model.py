import argparse
import os
import sys
from pathlib import Path

import torch
import wandb
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from isic_milk10k.constants import CLASS_NAMES
from isic_milk10k.data.dataset import Milk10kDataset
from isic_milk10k.data.transforms import get_valid_transforms
from isic_milk10k.models.fusion_model import DualImageMetadataModel
from isic_milk10k.utils.seed import set_seed


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--train-config", default="configs/train_baseline.yaml")
    parser.add_argument("--manifest", default="data/manifests/train_features_manifest.csv")
    parser.add_argument("--schema", default="data/manifests/metadata_schema.json")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--backbone", default="tf_efficientnet_b0")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--use-wandb", action="store_true")
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)
    train_cfg = load_yaml(args.train_config)

    set_seed(paths_cfg["project"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Milk10kDataset(
        manifest_path=args.manifest,
        metadata_schema_path=args.schema,
        image_size=args.image_size,
        transforms=get_valid_transforms(args.image_size),
        require_targets=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    batch = next(iter(loader))

    model = DualImageMetadataModel(
        backbone=args.backbone,
        num_classes=len(CLASS_NAMES),
        metadata_dim=dataset.metadata_dim,
        pretrained=args.pretrained,
        metadata_hidden_dim=train_cfg["model"]["metadata_hidden_dim"],
        dropout=train_cfg["model"]["dropout"],
    ).to(device)

    model.eval()

    clinical = batch["clinical_image"].to(device)
    dermoscopy = batch["dermoscopy_image"].to(device)
    metadata = batch["metadata"].to(device)
    targets = batch["targets"].to(device)

    with torch.no_grad():
        logits = model(
            clinical_image=clinical,
            dermoscopy_image=dermoscopy,
            metadata=metadata,
        )
        probabilities = torch.sigmoid(logits)

    print("\nSmoke test successful.")
    print("Device:", device)
    print("Dataset length:", len(dataset))
    print("Clinical image batch:", tuple(clinical.shape))
    print("Dermoscopy image batch:", tuple(dermoscopy.shape))
    print("Metadata batch:", tuple(metadata.shape))
    print("Targets batch:", tuple(targets.shape))
    print("Logits batch:", tuple(logits.shape))
    print("Probabilities batch:", tuple(probabilities.shape))
    print("Metadata dim:", dataset.metadata_dim)
    print("Sample lesions:", batch["lesion"])

    assert clinical.ndim == 4
    assert dermoscopy.ndim == 4
    assert metadata.ndim == 2
    assert targets.shape[1] == len(CLASS_NAMES)
    assert logits.shape[1] == len(CLASS_NAMES)

    if args.use_wandb:
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", paths_cfg["project"]["name"]),
            entity=os.environ.get("WANDB_ENTITY"),
            name="03_smoke_dataset_model",
            job_type="smoke_test",
            config={
                "manifest": args.manifest,
                "schema": args.schema,
                "batch_size": args.batch_size,
                "image_size": args.image_size,
                "backbone": args.backbone,
                "pretrained": args.pretrained,
                "metadata_dim": dataset.metadata_dim,
                "device": str(device),
                "num_classes": len(CLASS_NAMES),
            },
        )

        wandb.log(
            {
                "smoke/dataset_length": len(dataset),
                "smoke/metadata_dim": dataset.metadata_dim,
                "smoke/batch_size": args.batch_size,
                "smoke/logits_mean": logits.mean().item(),
                "smoke/probabilities_mean": probabilities.mean().item(),
            }
        )

        run.finish()


if __name__ == "__main__":
    main()
