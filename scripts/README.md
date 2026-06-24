# Scripts

## Core Training

| Script | Purpose |
|---|---|
| 04_train_fold.py | Train one fold |
| 08_predict_ensemble_submission.py | Generate 5-fold test predictions |
| 09_calibrate_thresholds_from_oof.py | Generate OOF predictions |

## Manifest Utilities

| Script | Purpose |
|---|---|
| 12_make_rare_oversampled_manifest.py | Create rare-class oversampled manifest |
| 19_make_external_masked_manifest.py | Create external masked-label manifest |

## Ensemble Utilities

| Script | Purpose |
|---|---|
| 14_optimize_oof_ensemble_weights.py | Optimize two-model OOF ensemble |
| 18_optimize_oof_ensemble_3models.py | Optimize Swin + ConvNeXt + B0 ensemble |

## External Data

| Script | Purpose |
|---|---|
| 16_select_archive_rare_external.py | Select rare examples from ISIC Archive metadata |
| 17_download_archive_rare_images.py | Download selected rare external images |
