# ISIC MILK10k Lesion Diagnosis

Codebase for MILK10k dual-image lesion diagnosis experiments.

## Goal

Train and ensemble multimodal lesion diagnosis models using:

- clinical close-up image
- dermoscopic image
- metadata
- 11 MILK10k diagnosis classes

## Main model families

- EfficientNet-B0 384
- ConvNeXt Base 384 rare oversampling
- Swin Base 384 rare oversampling
- Swin Base 384 external masked pretraining

## Current best non-external ensemble

OOF-optimized 3-model ensemble:

- Swin Base 384 rare-OS: 0.43
- ConvNeXt Base 384 rare-OS: 0.24
- EfficientNet-B0 384: 0.33

## External-data pipeline

External data is used with masked labels so unknown classes are ignored instead of treated as negatives.

External sources:

- ISIC 2019
- selected ISIC Archive rare-class images

Rare external positives include:

- BEN_OTH
- VASC
- DF
- INF
- MAL_OTH

## Repository layout

```text
configs/                 Training configs
scripts/                 Training, prediction, OOF, ensemble, external-data scripts
src/isic_milk10k/        Main Python package
docker_isic/             Algorithm container files
data/                    Placeholder data folders only
docs/                    Notes and reproducibility guides
Not included in Git

Large files are intentionally excluded:

datasets
checkpoints
W&B logs
submissions
external images
model weights

Use /mnt/data_storage, W&B, or cloud storage for large artifacts.
