# Reproducibility Guide

## Setup

    git clone git@github.com:sshemanth/isic-milk10k-aws.git
    cd isic-milk10k-aws

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## W&B

    unset WANDB_ENTITY
    export WANDB_PROJECT=isic-milk10k-aws
    export WANDB_MODE=online

## Long-Running Training

Use nohup for GPU runs:

    nohup bash -c '
    cd ~/isic-milk10k-aws
    source .venv/bin/activate
    export PYTHONUNBUFFERED=1

    PYTHONPATH=src python scripts/04_train_fold.py \
      --paths configs/paths.yaml \
      --train-config configs/train_gcp_l4_swin_base_384_35ep_bce_rareos.yaml \
      --manifest outputs/manifests/train_features_manifest_rare_os_fold0.csv \
      --schema data/gcp_dataset/manifests/metadata_schema.json \
      --data-root data/gcp_dataset \
      --fold 0 \
      --pretrained \
      --use-wandb
    ' > outputs/logs/train.nohup.log 2>&1 &

Monitor:

    tail -f outputs/logs/train.nohup.log
