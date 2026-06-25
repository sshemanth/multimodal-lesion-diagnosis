# MILK10k / ISIC Lesion Diagnosis Research Project

## Project
Rare-class-aware multimodal skin lesion diagnosis using paired clinical close-up images, dermoscopic images, and metadata.

## Task
MILK10k / ISIC lesion diagnosis benchmark with 11 target classes:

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

## Best official result
Best official score achieved: **0.515**

Best submission family:

- ConvNeXt-Base rare-oversampling model
- EfficientNet-B0 model
- Weighted probability ensemble: 70% ConvNeXt + 30% EfficientNet-B0
- MILK10k-only training
- No external lesion-labeled data used in the best official submission

## Main techniques
- Dual-image model using clinical and dermoscopic images
- Metadata fusion
- ImageNet-pretrained timm backbones
- EfficientNet-B0, ConvNeXt-Base, Swin-Base experiments
- Rare-class oversampling
- BCE loss with positive class weighting
- 5-fold cross-validation
- OOF ensemble weight search
- Test-time augmentation
- Docker/challenge submission packaging
- GCP L4 GPU training
- W&B experiment tracking

## Important finding
External-data pretraining and threshold scaling improved local OOF scores but did not reliably transfer to the hidden test leaderboard. The most robust official result came from the simpler MILK10k-only ConvNeXt + EfficientNet ensemble.

## Best files
Main best submission:
outputs/submissions/submission_ensemble_convnext_rareos_effb0_conv70_b030.csv

If exact filename differs, the official best was:
submission_ensemble_convnext_rareos_effb0_w70_conv30_b0

Other important files:
- configs/train_gcp_l4_effb0_384_30ep.yaml
- configs/train_gcp_l4_convnext_base_384_35ep_bce_rareos.yaml
- configs/train_gcp_l4_swin_base_384_35ep_bce_rareos.yaml
- scripts/12_make_rare_oversampled_manifest.py
- scripts/14_optimize_oof_ensemble_weights.py
- scripts/18_optimize_oof_ensemble_3models.py
- scripts/23_optimize_oof_ensemble_4models.py
