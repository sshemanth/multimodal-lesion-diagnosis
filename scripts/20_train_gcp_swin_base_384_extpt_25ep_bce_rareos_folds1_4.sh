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

INIT_CKPT="outputs/checkpoints/gcp_l4_swin_base_384_external_masked_pretrain/fold_0/best.pt"

for FOLD in 1 2 3 4
do
  echo "======================================"
  echo "Preparing rare-OS manifest for external-pretrained Swin fold ${FOLD}"
  echo "Started at: $(date)"
  echo "======================================"

  PYTHONPATH=src python scripts/12_make_rare_oversampled_manifest.py \
    --input data/gcp_dataset/manifests/train_features_manifest.csv \
    --fold ${FOLD} \
    --output outputs/manifests/train_features_manifest_rare_os_fold${FOLD}.csv

  echo "======================================"
  echo "Training external-pretrained Swin fold ${FOLD}"
  echo "Started at: $(date)"
  echo "======================================"

  PYTHONPATH=src python scripts/04_train_fold.py \
    --paths configs/paths.yaml \
    --train-config configs/train_gcp_l4_swin_base_384_extpt_25ep_bce_rareos.yaml \
    --manifest outputs/manifests/train_features_manifest_rare_os_fold${FOLD}.csv \
    --schema data/gcp_dataset/manifests/metadata_schema.json \
    --data-root data/gcp_dataset \
    --fold ${FOLD} \
    --pretrained \
    --init-checkpoint "${INIT_CKPT}" \
    --use-wandb \
    2>&1 | tee outputs/logs/gcp_l4_swin_base_384_extpt_25ep_bce_rareos_fold${FOLD}.log

  echo "Finished external-pretrained Swin fold ${FOLD} at: $(date)"
done

echo "All external-pretrained Swin folds 1-4 complete at: $(date)"
