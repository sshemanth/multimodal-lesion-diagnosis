import argparse
import json
import os
import re
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import wandb
import yaml

from isic_milk10k.constants import CLASS_NAMES
from isic_milk10k.data.prepare_data import (
    classify_csv,
    collect_csv_files,
    detect_image_col,
    detect_lesion_col,
    ensure_dir,
    infer_lesion_from_image_key,
    infer_modality_from_text,
    load_yaml,
    read_csv,
    stem_from_value,
)


def clean_name(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def detect_tables(raw_download_dir: Path):
    tables = {
        "train_metadata": None,
        "test_metadata": None,
        "supplemental_metadata": None,
        "ground_truth": None,
        "unknown": [],
    }

    for csv_path in collect_csv_files(raw_download_dir):
        df = read_csv(csv_path)
        kind = classify_csv(csv_path, df)
        print(f"{csv_path.name} -> {kind} | shape={df.shape}")

        if kind in tables and kind != "unknown" and tables[kind] is None:
            tables[kind] = df
        else:
            tables["unknown"].append((csv_path.name, df))

    return tables


def prepare_metadata_source(df: pd.DataFrame, source_tag: str) -> pd.DataFrame:
    df = df.copy()

    lesion_col = detect_lesion_col(df)
    image_col = detect_image_col(df)

    if lesion_col is not None:
        df["lesion"] = df[lesion_col].astype(str).str.strip()
    elif image_col is not None:
        df["lesion"] = df[image_col].apply(
            lambda x: infer_lesion_from_image_key(stem_from_value(x))
        )
    else:
        raise RuntimeError(f"Could not detect lesion or image column in metadata columns: {list(df.columns)}")

    if image_col is not None:
        df["_row_modality"] = df[image_col].apply(lambda x: infer_modality_from_text(str(x)))
    else:
        df["_row_modality"] = "unknown"

    drop_cols = set()
    if lesion_col:
        drop_cols.add(lesion_col)
    if image_col:
        drop_cols.add(image_col)

    drop_lower_keywords = [
        "diagnosis",
        "diagnostic",
        "label",
        "target",
        "class",
    ]

    feature_cols = []
    for col in df.columns:
        if col in drop_cols or col in ["lesion", "_row_modality"]:
            continue

        col_upper = col.upper()
        col_lower = col.lower()

        if col_upper in CLASS_NAMES:
            continue

        if any(k in col_lower for k in drop_lower_keywords):
            continue

        feature_cols.append(col)

    keep = ["lesion", "_row_modality"] + feature_cols
    out = df[keep].copy()

    rename_map = {}
    for col in feature_cols:
        rename_map[col] = clean_name(col)

    out = out.rename(columns=rename_map)
    return out


def is_numeric_like(series: pd.Series, min_ratio: float = 0.80) -> bool:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.notna().mean() >= min_ratio


def mode_or_missing(series: pd.Series):
    s = series.dropna().astype(str)
    s = s[s.str.len() > 0]
    if len(s) == 0:
        return "__MISSING__"
    return s.mode().iloc[0]


def aggregate_core(df: pd.DataFrame, feature_cols):
    rows = []

    for lesion, group in df.groupby("lesion"):
        row = {"lesion": lesion}

        for col in feature_cols:
            if is_numeric_like(group[col]):
                row[col] = pd.to_numeric(group[col], errors="coerce").mean()
            else:
                row[col] = mode_or_missing(group[col])

        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_metadata(df: pd.DataFrame, source_tag: str):
    feature_cols = [c for c in df.columns if c not in ["lesion", "_row_modality"]]

    if not feature_cols:
        return pd.DataFrame({"lesion": df["lesion"].unique()})

    all_agg = aggregate_core(df, feature_cols)
    all_agg = all_agg.rename(
        columns={c: f"meta_{source_tag}__all__{c}" for c in feature_cols}
    )

    merged = all_agg

    for modality in ["clinical", "dermoscopy"]:
        sub = df[df["_row_modality"] == modality].copy()

        if len(sub) == 0:
            continue

        mod_agg = aggregate_core(sub, feature_cols)
        mod_agg = mod_agg.rename(
            columns={c: f"meta_{source_tag}__{modality}__{c}" for c in feature_cols}
        )

        merged = merged.merge(mod_agg, on="lesion", how="left")

    return merged


def merge_metadata(base_manifest, metadata_tables):
    manifest = base_manifest.copy()

    for source_name, meta_df in metadata_tables:
        if meta_df is None:
            continue

        prepared = prepare_metadata_source(meta_df, source_name)
        aggregated = aggregate_metadata(prepared, source_name)

        print(f"Merging metadata source={source_name} | shape={aggregated.shape}")
        manifest = manifest.merge(aggregated, on="lesion", how="left")

    return manifest


def build_schema(train_df, test_df, max_categories=80):
    all_meta_cols = sorted(
        set([c for c in train_df.columns if c.startswith("meta_")])
        | set([c for c in test_df.columns if c.startswith("meta_")])
    )

    for col in all_meta_cols:
        if col not in train_df.columns:
            train_df[col] = np.nan
        if col not in test_df.columns:
            test_df[col] = np.nan

    numeric_stats = {}
    categorical_vocabs = {}

    for col in all_meta_cols:
        train_col = train_df[col]

        if is_numeric_like(train_col):
            values = pd.to_numeric(train_col, errors="coerce")
            median = float(values.median()) if values.notna().any() else 0.0
            mean = float(values.mean()) if values.notna().any() else 0.0
            std = float(values.std()) if values.notna().any() and float(values.std()) > 1e-8 else 1.0

            numeric_stats[col] = {
                "median": median,
                "mean": mean,
                "std": std,
            }
        else:
            values = (
                train_col.fillna("__MISSING__")
                .astype(str)
                .replace({"": "__MISSING__", "nan": "__MISSING__", "None": "__MISSING__"})
            )

            vocab = values.value_counts().head(max_categories).index.tolist()

            if "__MISSING__" not in vocab:
                vocab = ["__MISSING__"] + vocab

            if "__OTHER__" not in vocab:
                vocab = vocab + ["__OTHER__"]

            categorical_vocabs[col] = vocab

    metadata_dim = len(numeric_stats) + sum(len(v) for v in categorical_vocabs.values())

    schema = {
        "numeric_stats": numeric_stats,
        "categorical_vocabs": categorical_vocabs,
        "metadata_columns": all_meta_cols,
        "metadata_dim": metadata_dim,
        "class_names": CLASS_NAMES,
    }

    return train_df, test_df, schema


def upload_file(bucket, key, path):
    s3 = boto3.client("s3")
    print(f"Uploading {path} -> s3://{bucket}/{key}")
    s3.upload_file(str(path), bucket, key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--max-categories", type=int, default=80)
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)

    bucket = paths_cfg["s3"]["bucket"]
    processed_prefix = paths_cfg["s3"]["processed_prefix"].rstrip("/")

    raw_download_dir = Path(paths_cfg["local"]["raw_dir"]) / "downloads"
    manifest_dir = Path(paths_cfg["local"]["manifests_dir"])
    ensure_dir(manifest_dir)

    train_manifest_path = manifest_dir / "train_manifest.csv"
    test_manifest_path = manifest_dir / "test_manifest.csv"

    train_base = pd.read_csv(train_manifest_path)
    test_base = pd.read_csv(test_manifest_path)

    tables = detect_tables(raw_download_dir)

    train_metadata_sources = [
        ("main", tables["train_metadata"]),
        ("supplemental", tables["supplemental_metadata"]),
    ]

    test_metadata_sources = [
        ("main", tables["test_metadata"]),
    ]

    train_features = merge_metadata(train_base, train_metadata_sources)
    test_features = merge_metadata(test_base, test_metadata_sources)

    train_features, test_features, schema = build_schema(
        train_features,
        test_features,
        max_categories=args.max_categories,
    )

    train_out = manifest_dir / "train_features_manifest.csv"
    test_out = manifest_dir / "test_features_manifest.csv"
    schema_out = manifest_dir / "metadata_schema.json"

    train_features.to_csv(train_out, index=False)
    test_features.to_csv(test_out, index=False)

    with open(schema_out, "w") as f:
        json.dump(schema, f, indent=2)

    print("\nSaved:")
    print(train_out)
    print(test_out)
    print(schema_out)

    print("\nFeature manifest summary:")
    print("Train:", train_features.shape)
    print("Test:", test_features.shape)
    print("Metadata dim:", schema["metadata_dim"])
    print("Numeric metadata columns:", len(schema["numeric_stats"]))
    print("Categorical metadata columns:", len(schema["categorical_vocabs"]))

    for local_path in [train_out, test_out, schema_out]:
        key = f"{processed_prefix}/manifests/{local_path.name}"
        upload_file(bucket, key, local_path)

    if args.use_wandb:
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", paths_cfg["project"]["name"]),
            entity=os.environ.get("WANDB_ENTITY"),
            name="02_build_feature_manifests",
            job_type="feature_manifest",
            config={
                "train_shape": train_features.shape,
                "test_shape": test_features.shape,
                "metadata_dim": schema["metadata_dim"],
                "numeric_metadata_columns": len(schema["numeric_stats"]),
                "categorical_metadata_columns": len(schema["categorical_vocabs"]),
            },
        )

        artifact = wandb.Artifact(
            name="milk10k-feature-manifests",
            type="dataset",
            metadata={
                "metadata_dim": schema["metadata_dim"],
                "train_rows": len(train_features),
                "test_rows": len(test_features),
            },
        )

        artifact.add_file(str(train_out))
        artifact.add_file(str(test_out))
        artifact.add_file(str(schema_out))
        run.log_artifact(artifact)

        wandb.log(
            {
                "data/train_features_rows": len(train_features),
                "data/test_features_rows": len(test_features),
                "data/metadata_dim": schema["metadata_dim"],
                "preview/train_features": wandb.Table(dataframe=train_features.head(100)),
                "preview/test_features": wandb.Table(dataframe=test_features.head(100)),
            }
        )

        run.finish()


if __name__ == "__main__":
    main()
