#!/usr/bin/env bash
set -euo pipefail

cd ~/isic-milk10k-aws
source .venv/bin/activate

unset WANDB_ENTITY
export WANDB_PROJECT=isic-milk10k-aws
export WANDB_MODE=online
export PYTHONUNBUFFERED=1

mkdir -p outputs/logs
mkdir -p outputs/manifests

for FOLD in 1 2 3 4
do
  echo "======================================"
  echo "Preparing rare-oversampled manifest for fold ${FOLD}"
  echo "Started at: $(date)"
  echo "======================================"

  PYTHONPATH=src python scripts/12_make_rare_oversampled_manifest.py \
    --input data/gcp_dataset/manifests/train_features_manifest.csv \
    --fold ${FOLD} \
    --output outputs/manifests/train_features_manifest_rare_os_fold${FOLD}.csv

  echo "======================================"
  echo "Training ConvNeXt-Base 384 rare-OS fold ${FOLD}"
  echo "Started at: $(date)"
  echo "======================================"

  PYTHONPATH=src python scripts/04_train_fold.py \
    --paths configs/paths.yaml \
    --train-config configs/train_gcp_l4_convnext_base_384_35ep_bce_rareos.yaml \
    --manifest outputs/manifests/train_features_manifest_rare_os_fold${FOLD}.csv \
    --schema data/gcp_dataset/manifests/metadata_schema.json \
    --data-root data/gcp_dataset \
    --fold ${FOLD} \
    --pretrained \
    --use-wandb \
    2>&1 | tee outputs/logs/gcp_l4_convnext_base_384_35ep_bce_rareos_fold${FOLD}.log

  echo "Finished fold ${FOLD} at: $(date)"
done

echo "All ConvNeXt-Base rare-OS folds 1-4 complete at: $(date)"
