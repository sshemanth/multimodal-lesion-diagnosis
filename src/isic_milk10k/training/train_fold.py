import argparse
import json
import os
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import torch
from isic_milk10k.training.losses import build_loss
import wandb
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from isic_milk10k.constants import CLASS_NAMES
from isic_milk10k.data.dataset import Milk10kDataset
from isic_milk10k.data.transforms import get_train_transforms, get_valid_transforms
from isic_milk10k.models.fusion_model import DualImageMetadataModel
from isic_milk10k.training.losses import build_criterion
from isic_milk10k.training.metrics import multilabel_f1_from_logits
from isic_milk10k.utils.seed import set_seed


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def compute_pos_weight(train_df, max_pos_weight=20.0):
    labels = train_df[CLASS_NAMES].fillna(0).values.astype(np.float32)

    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos

    pos_weight = neg / np.maximum(pos, 1.0)
    pos_weight = np.clip(pos_weight, 1.0, max_pos_weight)

    return torch.tensor(pos_weight, dtype=torch.float32)


def make_fold_manifests(full_manifest_path, fold, output_dir, max_train_samples=None, max_val_samples=None, seed=42):
    df = pd.read_csv(full_manifest_path)

    train_df = df[df["fold"] != fold].copy()
    val_df = df[df["fold"] == fold].copy()

    if max_train_samples is not None and len(train_df) > max_train_samples:
        train_df = train_df.sample(n=max_train_samples, random_state=seed).reset_index(drop=True)

    if max_val_samples is not None and len(val_df) > max_val_samples:
        val_df = val_df.sample(n=max_val_samples, random_state=seed).reset_index(drop=True)

    ensure_dir(output_dir)

    train_path = Path(output_dir) / f"fold{fold}_train.csv"
    val_path = Path(output_dir) / f"fold{fold}_val.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    return train_path, val_path, train_df, val_df


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp_enabled):
    model.train()

    losses = []

    progress = tqdm(loader, desc="train", leave=False)

    for batch in progress:
        clinical = batch["clinical_image"].to(device, non_blocking=True)
        dermoscopy = batch["dermoscopy_image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_masks = batch.get("target_masks")
        if target_masks is not None:
            target_masks = target_masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(
                clinical_image=clinical,
                dermoscopy_image=dermoscopy,
                metadata=metadata,
            )
            if target_masks is not None and getattr(criterion, "uses_target_masks", False):
                loss = criterion(logits, targets, target_masks)
            else:
                loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(loss.detach().cpu().item())
        losses.append(loss_value)
        progress.set_postfix(loss=loss_value)

    if len(losses) == 0:
        raise RuntimeError(
            "No training batches were produced. "
            "Use more train samples, reduce batch_size, or check DataLoader drop_last."
        )

    return float(np.mean(losses))


@torch.no_grad()
def validate(model, loader, criterion, device, amp_enabled, threshold):
    model.eval()

    losses = []
    all_logits = []
    all_targets = []

    progress = tqdm(loader, desc="valid", leave=False)

    for batch in progress:
        clinical = batch["clinical_image"].to(device, non_blocking=True)
        dermoscopy = batch["dermoscopy_image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_masks = batch.get("target_masks")
        if target_masks is not None:
            target_masks = target_masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(
                clinical_image=clinical,
                dermoscopy_image=dermoscopy,
                metadata=metadata,
            )
            if target_masks is not None and getattr(criterion, "uses_target_masks", False):
                loss = criterion(logits, targets, target_masks)
            else:
                loss = criterion(logits, targets)

        losses.append(float(loss.detach().cpu().item()))
        all_logits.append(logits.detach().cpu())
        all_targets.append(targets.detach().cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    metrics = multilabel_f1_from_logits(
        logits=all_logits,
        targets=all_targets,
        threshold=threshold,
    )

    metrics["val_loss"] = float(np.mean(losses))
    return metrics


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_macro_f1, cfg, metadata):
    ensure_dir(Path(path).parent)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_macro_f1": best_macro_f1,
        "config": cfg,
        "metadata": metadata,
        "class_names": CLASS_NAMES,
    }

    torch.save(checkpoint, path)


def upload_to_s3(local_path, bucket, key):
    s3 = boto3.client("s3")
    print(f"Uploading {local_path} -> s3://{bucket}/{key}")
    s3.upload_file(str(local_path), bucket, key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--train-config", default="configs/train_debug.yaml")
    parser.add_argument("--manifest", default="data/manifests/train_features_manifest.csv")
    parser.add_argument("--schema", default="data/manifests/metadata_schema.json")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--upload-s3", action="store_true")
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)
    train_cfg = load_yaml(args.train_config)

    seed = int(paths_cfg["project"]["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(train_cfg["training"].get("mixed_precision", True)) and device.type == "cuda"

    image_size = int(train_cfg["data"]["image_size"])
    batch_size = int(train_cfg["training"]["batch_size"])
    num_workers = int(train_cfg["training"]["num_workers"])
    epochs = int(train_cfg["training"]["epochs"])
    threshold = float(train_cfg["validation"]["threshold"])

    pretrained = bool(train_cfg["model"].get("pretrained", False))
    if args.pretrained:
        pretrained = True
    if args.no_pretrained:
        pretrained = False

    fold_dir = Path("outputs/folds") / f"fold_{args.fold}"
    train_manifest_path, val_manifest_path, train_df, val_df = make_fold_manifests(
        full_manifest_path=args.manifest,
        fold=args.fold,
        output_dir=fold_dir,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        seed=seed,
    )

    train_dataset = Milk10kDataset(
        manifest_path=train_manifest_path,
        metadata_schema_path=args.schema,
        image_size=image_size,
        transforms=get_train_transforms(image_size),
        require_targets=True,
        data_root=args.data_root,
    )

    val_dataset = Milk10kDataset(
        manifest_path=val_manifest_path,
        metadata_schema_path=args.schema,
        image_size=image_size,
        transforms=get_valid_transforms(image_size),
        require_targets=True,
        data_root=args.data_root,
    )

    # Avoid zero-batch training when doing tiny smoke tests.
    # Keep drop_last only when the final batch would contain exactly 1 sample,
    # because BatchNorm layers can fail on batch size 1 during training.
    train_drop_last = len(train_dataset) > batch_size and (len(train_dataset) % batch_size == 1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=train_drop_last,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = DualImageMetadataModel(
        backbone=train_cfg["model"]["backbone"],
        num_classes=len(CLASS_NAMES),
        metadata_dim=train_dataset.metadata_dim,
        pretrained=pretrained,
        metadata_hidden_dim=int(train_cfg["model"]["metadata_hidden_dim"]),
        dropout=float(train_cfg["model"]["dropout"]),
    ).to(device)

    pos_weight = None
    if bool(train_cfg["training"].get("use_pos_weight", True)):
        pos_weight = compute_pos_weight(
            train_df,
            max_pos_weight=float(train_cfg["training"].get("max_pos_weight", 20.0)),
        ).to(device)

    criterion = build_criterion(
        train_cfg["training"]["loss"],
        pos_weight=pos_weight,
    )


    if args.init_checkpoint:
        print(f"Loading init checkpoint: {args.init_checkpoint}")
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
        if isinstance(checkpoint, dict):
            state = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint.get("model")
                or checkpoint
            )
        else:
            state = checkpoint

        if isinstance(state, dict) and any(str(k).startswith("module.") for k in state.keys()):
            state = {str(k).replace("module.", "", 1): v for k, v in state.items()}

        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded init checkpoint. Missing keys: {len(missing)} Unexpected keys: {len(unexpected)}")
        if missing:
            print("First missing keys:", missing[:20])
        if unexpected:
            print("First unexpected keys:", unexpected[:20])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["training"]["learning_rate"]),
        weight_decay=float(train_cfg["training"]["weight_decay"]),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    ckpt_dir = Path(train_cfg["checkpointing"]["output_dir"]) / train_cfg["experiment"]["name"] / f"fold_{args.fold}"
    ensure_dir(ckpt_dir)

    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    history_path = ckpt_dir / "history.json"

    run = None
    if args.use_wandb:
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", paths_cfg["project"]["name"]),
            entity=os.environ.get("WANDB_ENTITY"),
            name=f'{train_cfg["experiment"]["name"]}_fold{args.fold}',
            job_type="training",
            tags=[str(tag) for tag in train_cfg["experiment"].get("tags", [])],
            config={
                "paths": paths_cfg,
                "train": train_cfg,
                "fold": args.fold,
                "device": str(device),
                "metadata_dim": train_dataset.metadata_dim,
                "train_rows": len(train_dataset),
                "val_rows": len(val_dataset),
                "pretrained": pretrained,
            },
        )

    print("\nTraining setup")
    print("Device:", device)
    print("AMP:", amp_enabled)
    print("Fold:", args.fold)
    print("Train rows:", len(train_dataset))
    print("Val rows:", len(val_dataset))
    print("Train batches:", len(train_loader))
    print("Val batches:", len(val_loader))
    print("Backbone:", train_cfg["model"]["backbone"])
    print("Pretrained:", pretrained)
    print("Metadata dim:", train_dataset.metadata_dim)
    print("Checkpoint dir:", ckpt_dir)

    best_macro_f1 = -1.0
    history = []

    
    early_cfg = train_cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 8))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_monitor = str(early_cfg.get("monitor", "macro_f1"))
    early_mode = str(early_cfg.get("mode", "max"))

    epochs_without_improvement = 0
    best_monitor_value = -float("inf") if early_mode == "max" else float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
        )

        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            threshold=threshold,
        )

        scheduler.step()

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["val_loss"],
            "macro_f1": val_metrics["macro_f1"],
            "micro_f1": val_metrics["micro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
        }

        for class_name, class_f1 in zip(CLASS_NAMES, val_metrics["class_f1"]):
            epoch_record[f"f1/{class_name}"] = float(class_f1)

        history.append(epoch_record)

        print("\nEpoch", epoch)
        print(json.dumps(epoch_record, indent=2))


        metric_source = None

        for metric_name in ["metrics", "epoch_metrics", "val_metrics", "log_metrics", "log_row", "row", "record"]:
            obj = locals().get(metric_name)
            if isinstance(obj, dict) and ("macro_f1" in obj):
                metric_source = obj
                break

        if metric_source is None:
            for obj in locals().values():
                if isinstance(obj, dict) and ("macro_f1" in obj):
                    metric_source = obj
                    break

        if metric_source is None:
            raise RuntimeError("Early stopping could not find metrics dict containing macro_f1.")

        current_monitor_value = float(metric_source.get(early_monitor, metric_source["macro_f1"]))

        if early_mode == "max":
            improved_for_early_stop = current_monitor_value > best_monitor_value + early_min_delta
        else:
            improved_for_early_stop = current_monitor_value < best_monitor_value - early_min_delta

        if improved_for_early_stop:
            best_monitor_value = current_monitor_value
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if early_enabled:
            print(
                f"Early stopping monitor={early_monitor} "
                f"best={best_monitor_value:.6f} "
                f"current={current_monitor_value:.6f} "
                f"bad_epochs={epochs_without_improvement}/{early_patience}"
            )

            if epochs_without_improvement >= early_patience:
                print(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best {early_monitor}: {best_monitor_value:.6f}"
                )
                break

        if args.use_wandb:
            wandb.log(epoch_record, step=epoch)

        metadata = {
            "fold": args.fold,
            "epoch": epoch,
            "metadata_dim": train_dataset.metadata_dim,
            "threshold": threshold,
            "train_manifest": str(train_manifest_path),
            "val_manifest": str(val_manifest_path),
            "schema": str(args.schema),
            "pretrained": pretrained,
        }

        if train_cfg["checkpointing"].get("save_last", True):
            save_checkpoint(
                path=last_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_macro_f1=best_macro_f1,
                cfg=train_cfg,
                metadata=metadata,
            )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]

            if train_cfg["checkpointing"].get("save_best", True):
                save_checkpoint(
                    path=best_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_macro_f1=best_macro_f1,
                    cfg=train_cfg,
                    metadata=metadata,
                )

            print(f"New best Macro F1: {best_macro_f1:.5f}")

    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    if args.upload_s3:
        bucket = paths_cfg["s3"]["bucket"]
        models_prefix = paths_cfg["s3"]["models_prefix"].rstrip("/")
        base_key = f"{models_prefix}/{train_cfg['experiment']['name']}/fold_{args.fold}"

        upload_to_s3(best_path, bucket, f"{base_key}/best.pt")
        upload_to_s3(last_path, bucket, f"{base_key}/last.pt")
        upload_to_s3(history_path, bucket, f"{base_key}/history.json")

    if args.use_wandb:
        wandb.summary["best_macro_f1"] = best_macro_f1
        wandb.summary["best_checkpoint"] = str(best_path)

        if train_cfg["wandb"].get("log_artifacts", True):
            artifact = wandb.Artifact(
                name=f"{train_cfg['experiment']['name']}_fold{args.fold}_checkpoints",
                type="model",
                metadata={
                    "best_macro_f1": best_macro_f1,
                    "fold": args.fold,
                    "backbone": train_cfg["model"]["backbone"],
                },
            )

            if best_path.exists():
                artifact.add_file(str(best_path))
            if last_path.exists():
                artifact.add_file(str(last_path))
            if history_path.exists():
                artifact.add_file(str(history_path))

            run.log_artifact(artifact)

        run.finish()

    print("\nTraining complete.")
    print("Best Macro F1:", best_macro_f1)
    print("Best checkpoint:", best_path)
    print("Last checkpoint:", last_path)


if __name__ == "__main__":
    main()
