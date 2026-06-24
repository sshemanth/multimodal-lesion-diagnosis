# Data Documentation

## MILK10k Challenge Data

Challenge data is expected locally and is not committed.

Expected structure:

data/gcp_dataset/
- manifests/train_features_manifest.csv
- manifests/test_features_manifest.csv
- manifests/metadata_schema.json
- images/

## External Data

External data is stored outside the repository:

/mnt/data_storage/isic_external/

Currently used:

| Source | Images | Purpose |
|---|---:|---|
| ISIC 2019 | 25,331 | Clean dermoscopy pretraining |
| ISIC Archive rare selected | 5,103 | Rare-class positives |

## Masked Labels

External data does not annotate every MILK10k class. Each external sample has:

- class target columns,
- mask_class columns.

If mask_class = 0, that class is ignored in the loss.
