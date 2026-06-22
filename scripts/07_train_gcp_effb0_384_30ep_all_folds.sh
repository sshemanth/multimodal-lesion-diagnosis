#!/usr/bin/env bash
set -euo pipefail

cd ~/isic-milk10k-aws
source .venv/bin/activate

unset WANDB_ENTITY
export WANDB_PROJECT=isic-milk10k-aws
export WANDB_MODE=online
export PYTHONUNBUFFERED=1

mkdir -p outputs/logs

for FOLD in 0 1 2 3 4
do
  echo "======================================"
  echo "Starting fold ${FOLD}"
  echo "Started at: $(date)"
  echo "======================================"

  python scripts/04_train_fold.py \
    --paths configs/paths.yaml \
    --train-config configs/train_gcp_l4_effb0_384_30ep.yaml \
    --manifest data/gcp_dataset/manifests/train_features_manifest.csv \
    --schema data/gcp_dataset/manifests/metadata_schema.json \
    --data-root data/gcp_dataset \
    --fold ${FOLD} \
    --pretrained \
    --use-wandb \
    2>&1 | tee outputs/logs/gcp_l4_effb0_384_30ep_fold${FOLD}.log

  echo "Finished fold ${FOLD} at: $(date)"
done

echo "All folds complete at: $(date)"
