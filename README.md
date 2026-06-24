# Multimodal Skin Lesion Diagnosis for MILK10k / ISIC Challenge

This repository contains research code for multimodal skin-lesion diagnosis using paired clinical close-up images, dermoscopic images, and patient metadata.

The project was developed for the ISIC MILK10k lesion diagnosis benchmark and is being extended with external-data pretraining to improve recognition of rare diagnostic categories.

## Project Goal

The goal is to classify each lesion into 11 diagnostic groups:

- AKIEC
- BCC
- BEN_OTH
- BKL
- DF
- INF
- MAL_OTH
- MEL
- NV
- SCCKA
- VASC

The official metric is macro F1, so rare classes are as important as common classes. This makes the task challenging because classes such as MAL_OTH, INF, and BEN_OTH are severely underrepresented.

## Research Motivation

Most skin-lesion classification systems perform well on common diagnoses such as melanoma, nevus, and basal cell carcinoma, but performance often drops on rare or ambiguous diagnostic groups.

This project studies whether the following methods can improve macro-F1 performance:

- multimodal fusion of clinical and dermoscopic images,
- metadata-aware lesion classification,
- rare-class oversampling,
- architecture-diverse ensembling,
- out-of-fold validation,
- masked external-label pretraining.

## Current Status

Current strongest non-external system:

- Swin-Base 384 + ConvNeXt-Base 384 + EfficientNet-B0 ensemble
- OOF macro F1: 0.5762
- Best official score so far: 0.515

Current external-data pipeline:

- ISIC 2019 clean-label external data: 25,331 images
- ISIC Archive rare-class mined data: 5,103 images
- External masked-label Swin pretraining: running

The target leaderboard score is 0.7, but this has not yet been achieved. The current external-data pipeline is designed to address the rare-class bottleneck.

## Main Methods

### 1. Dual-Image Metadata Fusion

Each lesion is represented by:

- one clinical close-up image,
- one dermoscopic image,
- structured patient / lesion metadata.

The model extracts visual features from both image branches, combines them with metadata features, and predicts multilabel diagnostic probabilities.

### 2. Backbones Tested

Experiments include:

- EfficientNet-B0
- ConvNeXt-Base
- EfficientNetV2-M
- Swin-Base Patch4 Window12 384

Swin-Base currently gives the strongest single-fold validation result.

### 3. Rare-Class Oversampling

Rare training examples are oversampled for difficult classes:

- MAL_OTH
- BEN_OTH
- INF
- DF
- VASC

This improved leaderboard performance compared with the initial EfficientNet baseline.

### 4. Out-of-Fold Ensemble Optimization

Out-of-fold predictions are generated for each model family. Ensemble weights are optimized locally before leaderboard submission.

Current best OOF ensemble:

- Swin weight: 0.43
- ConvNeXt weight: 0.24
- EfficientNet-B0 weight: 0.33
- OOF macro F1: 0.5762

### 5. External Masked-Label Pretraining

External datasets do not annotate all 11 MILK10k classes. Therefore, the project uses masked BCE loss.

For each class:

- target value stores the label,
- mask value decides whether that class contributes to the loss.

This prevents unknown external labels from being treated as false negatives.

External data currently used:

| Source | Purpose |
|---|---|
| ISIC 2019 | Clean dermoscopy labels for MEL, NV, BCC, AKIEC, BKL, DF, VASC, SCCKA |
| ISIC Archive rare mining | Additional positives for BEN_OTH, INF, DF, VASC, MAL_OTH |

## Repository Structure

configs/
- Training configuration files.

src/isic_milk10k/
- Core Python package.

src/isic_milk10k/data/
- Dataset loading, metadata encoding, image preprocessing.

src/isic_milk10k/models/
- Dual-image metadata fusion model.

src/isic_milk10k/training/
- Training loop, losses, metrics, checkpointing.

scripts/
- Training, prediction, OOF, ensemble, and external-data utilities.

docs/
- Additional documentation.

reports/
- Figures and result summaries.

outputs/
- Generated logs, checkpoints, predictions, and OOF files. Not committed to Git.

## Data

The repository does not include challenge images, external images, checkpoints, or generated prediction files.

Expected local challenge data:

data/gcp_dataset/
- manifests/
- images/

Expected external data location:

/mnt/data_storage/isic_external/

## Reproducibility

Create environment:

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Train one fold:

    PYTHONPATH=src python scripts/04_train_fold.py \
      --paths configs/paths.yaml \
      --train-config configs/train_gcp_l4_swin_base_384_35ep_bce_rareos.yaml \
      --manifest outputs/manifests/train_features_manifest_rare_os_fold0.csv \
      --schema data/gcp_dataset/manifests/metadata_schema.json \
      --data-root data/gcp_dataset \
      --fold 0 \
      --pretrained \
      --use-wandb

Generate predictions:

    PYTHONPATH=src python scripts/08_predict_ensemble_submission.py \
      --train-config configs/train_gcp_l4_swin_base_384_35ep_bce_rareos.yaml \
      --test-manifest data/gcp_dataset/manifests/test_features_manifest.csv \
      --schema data/gcp_dataset/manifests/metadata_schema.json \
      --data-root data/gcp_dataset \
      --checkpoint-dir outputs/checkpoints/gcp_l4_swin_base_384_35ep_bce_rareos \
      --output outputs/submissions/submission_swin.csv \
      --batch-size 8 \
      --num-workers 8 \
      --tta 4

## Limitations

- This is research code, not a clinical diagnostic system.
- Rare classes remain difficult.
- External labels may not perfectly match the MILK10k ontology.
- Leaderboard results may differ from local OOF validation.

## Research Roadmap

- Complete external masked-label Swin pretraining.
- Fine-tune external-pretrained Swin on MILK10k.
- Generate OOF predictions for external-pretrained Swin.
- Compare against the current non-external ensemble.
- Add rare-class post-processing for MAL_OTH, INF, and BEN_OTH.
- Prepare final leaderboard submission after local validation.
- Write a short technical report with ablations and results.

## Intended Use

This repository is intended for research, benchmarking, and PhD admission portfolio review.
