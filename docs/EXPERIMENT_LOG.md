# Experiment Log

## Completed Experiments

| Experiment | Backbone | Setup | Local / OOF Result | Official Result | Notes |
|---|---|---|---:|---:|---|
| EfficientNet-B0 384 | EfficientNet-B0 | 5-fold, TTA | Fold0 0.5365 | 0.464 | First stable baseline |
| ConvNeXt rare-OS | ConvNeXt-Base | Rare oversampling, BCE | Fold0 0.5563 | 0.500 | Improved official score |
| ConvNeXt + B0 | Ensemble | Weighted average | OOF 0.5576 | 0.515 | Current best official |
| Swin rare-OS | Swin-Base 384 | Rare oversampling, BCE | Fold0 0.5800 | pending | Strongest single fold |
| Swin + ConvNeXt + B0 | Ensemble | OOF optimized | OOF 0.5762 | pending | Best non-external candidate |
| External masked pretrain | Swin-Base 384 | ISIC2019 + archive rare | running | pending | Designed for rare classes |

## Current Best Non-External Ensemble

- Swin: 0.43
- ConvNeXt: 0.24
- EfficientNet-B0: 0.33
- OOF macro F1: 0.5762

## Known Bottleneck

MAL_OTH is the most difficult class. Multiple models still produce near-zero F1 for this class. External rare-class mining found a small number of clean MAL_OTH examples, mainly Kaposi sarcoma.
