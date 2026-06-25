# 🔬 Rare-Class-Aware Multimodal Skin Lesion Diagnosis (MILK10k / ISIC)

An end-to-end deep learning pipeline for the **MILK10k / ISIC skin lesion diagnosis challenge**. The system performs multi-label classification across 11 distinct lesion categories by fusing dual-view imagery with patient and acquisition metadata.

This repository serves as a research engineering blueprint for handling severe class imbalance, multi-modal feature fusion, model ensembling, and reproducible challenge deployment.

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Google_Cloud-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white" alt="GCP" />
  <img src="https://img.shields.io/badge/Weights_%26_Biases-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=black" alt="W&B" />
  <img src="https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
</p>

---

## 🎯 Project Overview

The core objective is to predict **11 multi-label diagnosis classes** using three concurrent data streams:
1. **📸 Clinical close-up images**
2. **🔬 Dermoscopic images**
3. **📊 Patient & acquisition metadata**

### 🏆 Challenge Results & System Configuration
* **Best Official Challenge Score:** `0.515`
* **Winning Production Configuration:** A weighted probability ensemble consisting of **70% ConvNeXt-Base** (trained with rare-class oversampling) and **30% EfficientNet-B0** using strictly official MILK10k training data.

> ⚠️ **Important Research Finding:** Higher local Out-of-Fold (OOF) validation scores did not always translate to hidden-test performance. Complex Swin-heavy backbones, heavy external-data pretraining, and aggressive threshold scaling yielded high local metrics but suffered under domain shift on the hidden leaderboard. Robustness and simple, regularized model pipelines proved paramount.

---

## 🧬 Model Architecture & Strategy

The pipeline processes inputs through three parallel encoder branches before final classification:

* **Vision Encoders:** ImageNet-pretrained backbones (via `timm`) operating at $384 \times 384$ resolution to encode both clinical and dermoscopic views.
* **Metadata Branch:** A Multi-Layer Perceptron (MLP) processing demographic and acquisition features.
* **Fusion Head:** Combines the image embeddings and metadata features into a unified vector passed to a multi-label classification head.

### ⚖️ Handling Class Imbalance
To stabilize and improve predictions on low-frequency classes (such as `BEN_OTH`, `INF`, `MAL_OTH`, `DF`, and `VASC`), the pipeline incorporates:
* **Rare-Class Oversampling (OS)** injected directly into the training manifests.
* **Positive-Class-Weighted Binary Cross-Entropy (BCE) Loss**.
* **Masked Label Loss** for external datasets (ISIC 2019 / Archive) ensuring missing or unmapped labels do not falsely penalize models during pretraining.

---

## 📊 Benchmark Experiments

| Method / Model Setup | External Data | Local OOF Score | Official Test Score |
| :--- | :---: | :---: | :---: |
| EfficientNet-B0 5-fold (Baseline) | No | 0.452 | 0.464 |
| ConvNeXt-Base (Rare-OS) 5-fold | No | 0.491 | 0.500 |
| **ConvNeXt-Base + EfficientNet-B0 Ensemble** | **No** | **0.504** | **0.515 (Best)** |
| Swin-Base / External Pretrained Ensembles | Yes | *Higher* | *Lower (Overfit)* |

### 🛑 Limitations & Disclaimers
* **Imbalance Sensitivity** Extreme low-frequency categories like MAL_OTH remain inherently challenging across all evaluated architectures.-
* **Scope** This system was developed purely for research engineering validation and challenge benchmarking; it is not intended, certified, or safe for real-world clinical diagnosis or live healthcare deployment.

---

## 📁 Repository Structure

```text
├── configs/             # YAML configurations for model architectures & hyperparameters
├── docker_isic/         # Dockerfiles and container configurations for inference submission
├── scripts/             # Python workflows for training, cross-validation, ensembling, and inference
├── src/isic_milk10k/    # Main package source code
│   ├── data/            # PyTorch Datasets, loaders, and Albumentations transforms
│   ├── models/          # Dual-image + metadata fusion model definitions
│   └── training/        # Training loops, optimization steps, and custom loss functions
├── outputs/             # Generated artifacts (OOF predictions, submission CSVs, manifests)
└── docs/                # Research notes, experiment logs, and reproducibility guides
