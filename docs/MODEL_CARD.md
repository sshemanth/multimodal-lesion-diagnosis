# Model Card

## Model Type

Dual-image metadata fusion model for multilabel skin-lesion diagnosis.

## Inputs

- Clinical close-up image
- Dermoscopic image
- Metadata

## Outputs

Probability scores for 11 diagnostic groups:

AKIEC, BCC, BEN_OTH, BKL, DF, INF, MAL_OTH, MEL, NV, SCCKA, VASC

## Training

The model is trained with multilabel BCE-style losses. Rare-class oversampling and external masked-label pretraining are used to improve macro-F1.

## Limitations

- Not intended for clinical use.
- Rare classes remain difficult.
- External labels may not perfectly match the challenge ontology.
- Leaderboard score may differ from local validation.

## Intended Use

Research and benchmarking only.
