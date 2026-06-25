# Rare-Class-Aware Multimodal Skin Lesion Diagnosis on MILK10k / ISIC

This repository contains an end-to-end deep learning pipeline for the MILK10k / ISIC skin lesion diagnosis challenge. The task is to predict 11 lesion categories using paired clinical close-up and dermoscopic images, together with patient and acquisition metadata.

The project was developed as a research engineering project focused on multimodal medical image classification, rare-class imbalance, model ensembling, and reproducible challenge submission packaging.

## Project Summary

The final system uses a MILK10k-only ensemble of ConvNeXt-Base and EfficientNet-B0 models trained with 5-fold cross-validation, rare-class oversampling, positive-class-weighted BCE loss, metadata fusion, and test-time augmentation.

**Best official challenge score:** `0.515`

**Best submitted system:**

* ConvNeXt-Base rare-class-oversampled 5-fold model
* EfficientNet-B0 5-fold model
* Weighted probability ensemble
* 70% ConvNeXt-Base + 30% EfficientNet-B0
* Official MILK10k training data only
* No external lesion-labeled data used in the best official submission

## Task

The benchmark requires multi-label lesion diagnosis over 11 classes:

```text
AKIEC
BCC
BEN_OTH
BKL
DF
INF
MAL_OTH
MEL
NV
SCCKA
VASC
```

The model uses:

* Clinical close-up image
* Dermoscopic image
* Metadata features
* Multi-label binary targets
* Fixed threshold evaluation at 0.5

## Key Features

* Dual-image input pipeline for clinical and dermoscopic images
* Metadata encoding and fusion with image embeddings
* ImageNet-pretrained backbones from `timm`
* EfficientNet-B0, ConvNeXt-Base, Swin-Base, and ConvNeXt-Large experiments
* Rare-class oversampling for underrepresented classes
* Positive-class-weighted BCE loss
* 5-fold cross-validation
* Out-of-fold prediction generation
* Ensemble weight search
* Test-time augmentation
* Challenge-ready submission CSV generation
* Dockerized inference package
* GCP L4 GPU training workflow
* W&B experiment tracking
* Failure analysis of OOF-to-hidden-test mismatch

## Best Result

| Method                                   | External Data | Official Score |
| ---------------------------------------- | ------------: | -------------: |
| EfficientNet-B0 5-fold                   |            No |          0.464 |
| ConvNeXt-Base rare-OS 5-fold             |            No |          0.500 |
| ConvNeXt-Base + EfficientNet-B0 ensemble |            No |      **0.515** |

The best official submission was produced by a weighted ensemble:

```text
70% ConvNeXt-Base rare-oversampling model
30% EfficientNet-B0 model
```

## Important Finding

Several larger or more complex experiments improved local out-of-fold validation but did not improve hidden-test leaderboard performance. In particular, Swin-heavy ensembles, external-data pretraining, and threshold scaling produced strong local OOF scores but transferred poorly to the official hidden test set.

This project therefore highlights an important lesson in medical image challenge work:

> Higher local OOF performance does not always transfer to hidden-test performance, especially under rare-class imbalance and domain shift.

## Repository Structure

```text
.
├── configs/                 # Training configurations
├── docker_isic/             # Dockerized inference package
├── scripts/                 # Training, prediction, ensembling, and utility scripts
├── src/                     # Main Python package
│   └── isic_milk10k/
│       ├── data/            # Dataset and transform logic
│       ├── models/          # Dual-image + metadata model
│       └── training/        # Training loop and losses
├── outputs/
│   ├── submissions/         # Final submission CSV files
│   ├── manifests/           # Generated training manifests
│   └── oof_ensembles/       # OOF ensemble outputs, where available
├── requirements.txt
├── PROJECT_SUMMARY.md
└── README.md
```

Large files such as raw images, checkpoints, W&B logs, and training logs are intentionally excluded from Git.

## Model Overview

The model architecture uses three main input streams:

1. Clinical close-up image encoder
2. Dermoscopic image encoder
3. Metadata encoder

Image features are extracted using ImageNet-pretrained CNN/Transformer backbones. Metadata features are processed through a small MLP branch. The resulting embeddings are fused and passed to a multi-label classification head.

The best-performing official system used ConvNeXt-Base and EfficientNet-B0 models trained separately and fused at prediction time.

## Training Strategy

The main training setup used:

* Image size: `384 x 384`
* Loss: binary cross-entropy with logits
* Positive class weighting
* Rare-class oversampling
* 5-fold cross-validation
* Mixed precision training
* Test-time augmentation during inference
* Macro-F1-oriented validation monitoring

Rare-class oversampling was used for difficult low-frequency classes such as:

```text
BEN_OTH
INF
MAL_OTH
DF
VASC
```

## Example Training Command

```bash
cd ~/isic-milk10k-aws
source .venv/bin/activate

PYTHONPATH=src python scripts/04_train_fold.py \
  --paths configs/paths.yaml \
  --train-config configs/train_gcp_l4_convnext_base_384_35ep_bce_rareos.yaml \
  --manifest outputs/manifests/train_features_manifest_rare_os_fold0.csv \
  --schema data/gcp_dataset/manifests/metadata_schema.json \
  --data-root data/gcp_dataset \
  --fold 0 \
  --pretrained \
  --use-wandb
```

## Example Prediction Command

```bash
PYTHONPATH=src python scripts/24_predict_test_from_folds.py \
  --train-config configs/train_gcp_l4_convnext_base_384_35ep_bce_rareos.yaml \
  --manifest data/gcp_dataset/manifests/test_features_manifest.csv \
  --schema data/gcp_dataset/manifests/metadata_schema.json \
  --data-root data/gcp_dataset \
  --checkpoint-dir outputs/checkpoints/gcp_l4_convnext_base_384_35ep_bce_rareos \
  --output outputs/submissions/submission_convnext_base_384_35ep_bce_rareos_5fold_tta4_lesion_id.csv \
  --batch-size 4 \
  --num-workers 8 \
  --tta 4
```

## Docker Container

The challenge inference container is located in:

```text
docker_isic/
```

Build the Docker image:

```bash
docker build \
  -f docker_isic/Dockerfile \
  -t sshemanth/isic-milk10k:final-0515 \
  docker_isic
```

Smoke test:

```bash
docker run --rm --entrypoint python sshemanth/isic-milk10k:final-0515 - <<'PY'
import torch
import timm
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("timm ok")
PY
```

Push to Docker Hub:

```bash
docker push sshemanth/isic-milk10k:final-0515
```

## Reproducibility Notes

This repository focuses on code, configuration, and inference packaging. The following are not included in Git:

* Raw challenge images
* External ISIC data
* Large model checkpoints
* W&B run folders
* Training logs
* Python virtual environment

To reproduce training exactly, the official dataset and trained checkpoints are required. To reproduce the code workflow, use the included configs, scripts, and Docker package.

## Lessons Learned

1. ConvNeXt-Base transferred better to the hidden test set than some locally stronger Swin-heavy ensembles.
2. EfficientNet-B0 was weaker individually but improved the final ensemble.
3. Rare-class oversampling helped stabilize low-frequency categories.
4. External data and threshold scaling increased local OOF scores but did not reliably improve hidden-test performance.
5. Hidden-test robustness was more important than maximizing local OOF.

## Limitations

* Very rare classes, especially `MAL_OTH`, remained difficult.
* Local validation did not perfectly match the hidden leaderboard distribution.
* The final best model is an empirical ensemble rather than a novel architecture.
* The system is intended for research and challenge benchmarking, not clinical deployment.

## Resume Summary

Built an end-to-end multimodal skin lesion diagnosis pipeline for the ISIC/MILK10k challenge using paired clinical and dermoscopic images with metadata fusion, rare-class oversampling, 5-fold ConvNeXt/EfficientNet ensembling, Dockerized inference, and official leaderboard submission, achieving a best official score of 0.515.

## Technologies

* Python
* PyTorch
* timm
* Albumentations
* scikit-learn
* pandas / NumPy
* Docker
* Google Cloud Platform
* NVIDIA L4 GPU
* W&B experiment tracking

## Status

Project completed as an independent research engineering project.

