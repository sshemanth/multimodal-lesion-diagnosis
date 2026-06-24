# 🔬 ISIC MILK10k Lesion Diagnosis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Framework-PyTorch](https://img.shields.io/badge/framework-PyTorch-%23EE4C2C.svg)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/container-Docker-blue.svg)](https://www.docker.com/)

Official codebase for the **MILK10k dual-image lesion diagnosis experiments**. This repository contains the training, ensembling, and inference pipelines for multimodal classification of skin lesions.

---

## 🎯 Goal

The objective of this project is to train and ensemble robust multimodal lesion diagnosis models. The pipeline leverages multiple data streams to classify skin lesions across **11 MILK10k diagnosis classes**:

* **📸 Clinical close-up images**
* **🔬 Dermoscopic images**
* **📊 Patient metadata**

---

## 🧬 Main Model Families

We evaluate and train several state-of-the-art vision backbones, optimized for 384x384 resolution:

* **EfficientNet-B0 384** (Baseline)
* **ConvNeXt Base 384** (With rare class oversampling)
* **Swin Base 384** (With rare class oversampling)
* **Swin Base 384** (With external masked pretraining)

---

## 🏆 Current Best Non-External Ensemble

Our current top-performing pipeline utilizes an Out-of-Fold (OOF) optimized 3-model ensemble weight distribution:

| Model Family | Variant / Strategy | Ensemble Weight |
| :--- | :--- | :---: |
| **Swin Base 384** | Rare-OS (Oversampling) | `0.43` |
| **EfficientNet-B0 384** | Baseline | `0.33` |
| **ConvNeXt Base 384** | Rare-OS (Oversampling) | `0.24` |

---

## 🌐 External Data Pipeline

To combat class imbalance, external data is integrated using a **masked label loss function**. This ensures that unknown or unmapped classes from external sources are safely ignored rather than falsely penalized as negatives.

### External Sources
* ISIC 2019 Dataset
* Selected high-quality rare-class images from the ISIC Archive

### Target Rare External Positives
* `BEN_OTH` (Other Benign)
* `VASC` (Vascular Lesions)
* `DF` (Dermatofibroma)
* `INF` (Infectious)
* `MAL_OTH` (Other Malignant)

---

## 📁 Repository Layout

```text
├── configs/                # Training configuration files (YAML/JSON)
├── scripts/                # Training, prediction, OOF evaluation, and ensembling scripts
├── src/
│   └── isic_milk10k/       # Main Python source package (datasets, models, losses)
├── docker_isic/            # Dockerfiles and algorithm container configuration
├── data/                   # Directory placeholders (Data structure setup)
└── docs/                   # Research notes and reproducibility guides
