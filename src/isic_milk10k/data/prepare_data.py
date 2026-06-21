import argparse
import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import wandb
import yaml
from sklearn.model_selection import StratifiedKFold

from isic_milk10k.constants import CLASS_NAMES, IMAGE_EXTENSIONS


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def clean_archive_stem(path: Path) -> str:
    name = path.name
    for suffix in [".tar.gz", ".tgz", ".zip", ".tar"]:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def list_s3_objects(bucket, prefix):
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")

    objects = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if not obj["Key"].endswith("/"):
                objects.append(obj["Key"])
    return objects


def download_s3_objects(bucket, prefix, local_dir):
    ensure_dir(local_dir)
    s3 = boto3.client("s3")
    keys = list_s3_objects(bucket, prefix)

    downloaded = []
    for key in keys:
        filename = Path(key).name
        local_path = Path(local_dir) / filename
        print(f"Downloading s3://{bucket}/{key} -> {local_path}")
        s3.download_file(bucket, key, str(local_path))
        downloaded.append(local_path)

    return downloaded


def detect_split_from_name(name: str) -> str:
    lower = name.lower()
    if "test" in lower or "benchmark" in lower:
        return "test"
    if "train" in lower or "training" in lower:
        return "train"
    return "unknown"


def extract_archives(raw_download_dir, extracted_dir):
    ensure_dir(extracted_dir)

    archive_paths = []
    for path in Path(raw_download_dir).iterdir():
        lower = path.name.lower()
        if lower.endswith(".zip") or lower.endswith(".tar") or lower.endswith(".tar.gz") or lower.endswith(".tgz"):
            archive_paths.append(path)

    extracted = []

    for archive_path in archive_paths:
        split = detect_split_from_name(archive_path.name)
        archive_name = clean_archive_stem(archive_path)
        out_dir = Path(extracted_dir) / split / archive_name
        ensure_dir(out_dir)

        print(f"Extracting {archive_path} -> {out_dir}")

        if archive_path.name.lower().endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(out_dir)
        elif (
            archive_path.name.lower().endswith(".tar")
            or archive_path.name.lower().endswith(".tar.gz")
            or archive_path.name.lower().endswith(".tgz")
        ):
            with tarfile.open(archive_path, "r:*") as tf:
                tf.extractall(out_dir)
        else:
            print(f"Skipping unsupported archive: {archive_path}")
            continue

        extracted.append(str(out_dir))

    return extracted


def collect_csv_files(raw_download_dir):
    return sorted(Path(raw_download_dir).glob("*.csv"))


def read_csv(path):
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def classify_csv(path, df):
    name = path.name.lower()
    upper_cols = {c.upper() for c in df.columns}

    if any(c in upper_cols for c in CLASS_NAMES) or "ground" in name or "truth" in name:
        return "ground_truth"

    if "supp" in name:
        return "supplemental_metadata"

    if "test" in name or "benchmark" in name:
        return "test_metadata"

    if "train" in name or "training" in name:
        return "train_metadata"

    return "unknown"


def load_tables(raw_download_dir):
    csv_paths = collect_csv_files(raw_download_dir)

    tables = {
        "train_metadata": None,
        "test_metadata": None,
        "supplemental_metadata": None,
        "ground_truth": None,
        "unknown": [],
    }

    for path in csv_paths:
        df = read_csv(path)
        kind = classify_csv(path, df)

        print("\n" + "=" * 80)
        print(f"CSV: {path}")
        print(f"Detected as: {kind}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")

        if kind in tables and kind != "unknown":
            if tables[kind] is None:
                tables[kind] = df
            else:
                print(f"Warning: duplicate table type {kind}; appending to unknown list.")
                tables["unknown"].append((path.name, df))
        else:
            tables["unknown"].append((path.name, df))

    return tables


def normalize_string(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def stem_from_value(value):
    value = normalize_string(value)
    value = value.replace("\\", "/")
    return Path(value).stem


def find_column(df, candidates):
    if df is None:
        return None

    lower_map = {c.lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    for col in df.columns:
        col_lower = col.lower()
        for candidate in candidates:
            if candidate.lower() in col_lower:
                return col

    return None


def detect_lesion_col(df):
    return find_column(
        df,
        [
            "lesion",
            "lesion_id",
            "lesionid",
            "lesion_identifier",
            "case_id",
            "case",
        ],
    )


def detect_image_col(df):
    return find_column(
        df,
        [
            "image",
            "image_id",
            "imageid",
            "isic_id",
            "isic",
            "filename",
            "file_name",
            "image_name",
            "image_path",
        ],
    )


def detect_modality_col(df):
    return find_column(
        df,
        [
            "modality",
            "image_type",
            "image type",
            "type",
            "acquisition",
            "capture_type",
            "view",
        ],
    )


def infer_modality_from_text(text):
    text = normalize_string(text).lower()

    if "derm" in text or "scope" in text:
        return "dermoscopy"

    if "clinical" in text or "close" in text or "overview" in text or "macro" in text:
        return "clinical"

    return "unknown"


def infer_lesion_from_image_key(image_key):
    key = normalize_string(image_key)

    removals = [
        "_clinical",
        "-clinical",
        "_clinic",
        "-clinic",
        "_closeup",
        "-closeup",
        "_close_up",
        "-close-up",
        "_dermoscopy",
        "-dermoscopy",
        "_dermoscopic",
        "-dermoscopic",
        "_derm",
        "-derm",
    ]

    lower = key.lower()
    for token in removals:
        if lower.endswith(token):
            return key[: -len(token)]

    return key


def build_image_index(extracted_dir):
    rows = []

    for path in Path(extracted_dir).rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            split = "unknown"
            parts_lower = [p.lower() for p in path.parts]
            if "train" in parts_lower or "training" in parts_lower:
                split = "train"
            elif "test" in parts_lower or "benchmark" in parts_lower:
                split = "test"

            rows.append(
                {
                    "image_key": path.stem,
                    "filename": path.name,
                    "image_path": str(path),
                    "split_from_path": split,
                    "modality_from_filename": infer_modality_from_text(path.name),
                }
            )

    image_index = pd.DataFrame(rows)

    if image_index.empty:
        raise RuntimeError(
            "No images found after extraction. Check whether the downloaded image archives extracted correctly."
        )

    print("\nImage index summary:")
    print(image_index["split_from_path"].value_counts(dropna=False))
    print("Total images:", len(image_index))

    return image_index


def attach_image_paths(meta_df, image_index):
    df = meta_df.copy()

    lesion_col = detect_lesion_col(df)
    image_col = detect_image_col(df)
    modality_col = detect_modality_col(df)

    if image_col is None:
        raise RuntimeError(
            f"Could not detect image column. Metadata columns are: {list(df.columns)}"
        )

    if lesion_col is None:
        print("Warning: could not detect lesion column. Deriving lesion IDs from image names.")
        df["lesion"] = df[image_col].apply(lambda x: infer_lesion_from_image_key(stem_from_value(x)))
        lesion_col = "lesion"
    else:
        df = df.rename(columns={lesion_col: "lesion"})
        lesion_col = "lesion"

    df["image_key"] = df[image_col].apply(stem_from_value)

    if modality_col is not None:
        df["modality"] = df[modality_col].apply(infer_modality_from_text)
    else:
        df["modality"] = df["image_key"].apply(infer_modality_from_text)

    image_path_map = image_index.drop_duplicates("image_key").set_index("image_key")["image_path"].to_dict()
    filename_map = image_index.drop_duplicates("filename").set_index("filename")["image_path"].to_dict()

    df["image_path"] = df["image_key"].map(image_path_map)

    missing_mask = df["image_path"].isna()
    if missing_mask.any():
        df.loc[missing_mask, "image_path"] = df.loc[missing_mask, image_col].map(filename_map)

    matched = df["image_path"].notna().sum()
    print(f"Matched image paths: {matched}/{len(df)}")

    return df


def build_label_table(ground_truth_df):
    if ground_truth_df is None:
        print("Warning: no ground truth CSV detected.")
        return None

    df = ground_truth_df.copy()
    lesion_col = detect_lesion_col(df)

    if lesion_col is None:
        raise RuntimeError(
            f"Could not detect lesion column in ground truth. Columns: {list(df.columns)}"
        )

    df = df.rename(columns={lesion_col: "lesion"})

    upper_to_original = {c.upper(): c for c in df.columns}
    class_cols_found = [upper_to_original[c] for c in CLASS_NAMES if c in upper_to_original]

    if len(class_cols_found) == len(CLASS_NAMES):
        label_df = df[["lesion"] + class_cols_found].copy()
        rename_map = {upper_to_original[c]: c for c in CLASS_NAMES}
        label_df = label_df.rename(columns=rename_map)

        for c in CLASS_NAMES:
            label_df[c] = label_df[c].astype(float)

        return label_df

    diagnosis_col = find_column(
        df,
        [
            "diagnosis",
            "diagnostic",
            "diagnosis_category",
            "category",
            "dx",
            "label",
            "target",
        ],
    )

    if diagnosis_col is None:
        raise RuntimeError(
            "Could not detect class columns or a diagnosis column in ground truth. "
            f"Columns: {list(df.columns)}"
        )

    label_df = df[["lesion", diagnosis_col]].copy()
    label_df[diagnosis_col] = label_df[diagnosis_col].astype(str).str.upper().str.strip()

    for class_name in CLASS_NAMES:
        label_df[class_name] = (label_df[diagnosis_col] == class_name).astype(float)

    return label_df[["lesion"] + CLASS_NAMES]


def choose_first_path(group, modality_name):
    subset = group[group["modality"] == modality_name]
    if len(subset) > 0:
        return subset["image_path"].dropna().iloc[0] if subset["image_path"].notna().any() else ""

    return ""


def build_lesion_manifest(image_manifest, label_df=None):
    rows = []

    for lesion, group in image_manifest.groupby("lesion"):
        split = group["split"].mode().iloc[0] if "split" in group.columns else "unknown"

        clinical_path = choose_first_path(group, "clinical")
        dermoscopy_path = choose_first_path(group, "dermoscopy")

        valid_paths = group["image_path"].dropna().tolist()

        if clinical_path == "" and dermoscopy_path == "" and len(valid_paths) >= 2:
            clinical_path = valid_paths[0]
            dermoscopy_path = valid_paths[1]
        elif clinical_path == "" and len(valid_paths) == 1:
            clinical_path = valid_paths[0]

        rows.append(
            {
                "lesion": lesion,
                "split": split,
                "clinical_image_path": clinical_path,
                "dermoscopy_image_path": dermoscopy_path,
                "num_images": int(group["image_path"].notna().sum()),
                "num_metadata_rows": int(len(group)),
            }
        )

    lesion_manifest = pd.DataFrame(rows)

    if label_df is not None:
        lesion_manifest = lesion_manifest.merge(label_df, on="lesion", how="left")

    return lesion_manifest


def create_folds(train_manifest, n_splits, seed):
    train_manifest = train_manifest.copy()

    available_labels = [c for c in CLASS_NAMES if c in train_manifest.columns]

    if not available_labels:
        train_manifest["fold"] = -1
        return train_manifest

    label_matrix = train_manifest[available_labels].fillna(0).values

    if label_matrix.sum() == 0:
        train_manifest["fold"] = -1
        return train_manifest

    primary_label = np.argmax(label_matrix, axis=1)

    unique, counts = np.unique(primary_label, return_counts=True)
    min_count = counts.min()
    actual_splits = min(n_splits, int(min_count))

    if actual_splits < 2:
        print("Warning: not enough samples per class to create folds.")
        train_manifest["fold"] = -1
        return train_manifest

    train_manifest["fold"] = -1

    skf = StratifiedKFold(
        n_splits=actual_splits,
        shuffle=True,
        random_state=seed,
    )

    for fold, (_, val_idx) in enumerate(skf.split(train_manifest, primary_label)):
        train_manifest.loc[train_manifest.index[val_idx], "fold"] = fold

    return train_manifest


def save_outputs(
    image_manifest,
    lesion_manifest,
    train_manifest,
    test_manifest,
    summary,
    manifest_dir,
    prepare_cfg,
):
    ensure_dir(manifest_dir)

    image_path = Path(manifest_dir) / prepare_cfg["outputs"]["image_manifest"]
    lesion_path = Path(manifest_dir) / prepare_cfg["outputs"]["lesion_manifest"]
    train_path = Path(manifest_dir) / prepare_cfg["outputs"]["train_manifest"]
    test_path = Path(manifest_dir) / prepare_cfg["outputs"]["test_manifest"]
    summary_path = Path(manifest_dir) / prepare_cfg["outputs"]["data_summary"]

    image_manifest.to_csv(image_path, index=False)
    lesion_manifest.to_csv(lesion_path, index=False)
    train_manifest.to_csv(train_path, index=False)
    test_manifest.to_csv(test_path, index=False)

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved manifests:")
    print(image_path)
    print(lesion_path)
    print(train_path)
    print(test_path)
    print(summary_path)

    return [image_path, lesion_path, train_path, test_path, summary_path]


def upload_manifests_to_s3(files, bucket, processed_prefix):
    s3 = boto3.client("s3")
    prefix = processed_prefix.rstrip("/") + "/manifests/"

    for path in files:
        key = prefix + Path(path).name
        print(f"Uploading {path} -> s3://{bucket}/{key}")
        s3.upload_file(str(path), bucket, key)


def log_to_wandb(files, summary, train_manifest, test_manifest, paths_cfg, prepare_cfg):
    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", paths_cfg["project"]["name"]),
        entity=os.environ.get("WANDB_ENTITY"),
        name=prepare_cfg["wandb"]["run_name"],
        job_type="data_preparation",
        config=summary,
    )

    wandb.log(
        {
            "data/train_lesions": summary["train_lesions"],
            "data/test_lesions": summary["test_lesions"],
            "data/train_images": summary["train_image_rows"],
            "data/test_images": summary["test_image_rows"],
            "data/total_images_found": summary["total_images_found"],
            "data/missing_clinical_train": summary["missing_clinical_train"],
            "data/missing_dermoscopy_train": summary["missing_dermoscopy_train"],
        }
    )

    artifact = wandb.Artifact(
        name=prepare_cfg["wandb"]["artifact_name"],
        type="dataset",
        metadata=summary,
    )

    for path in files:
        artifact.add_file(str(path))

    run.log_artifact(artifact)

    train_preview = train_manifest.head(200).copy()
    test_preview = test_manifest.head(200).copy()

    wandb.log(
        {
            "preview/train_manifest": wandb.Table(dataframe=train_preview),
            "preview/test_manifest": wandb.Table(dataframe=test_preview),
        }
    )

    run.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--train-config", default="configs/train_baseline.yaml")
    parser.add_argument("--prepare-config", default="configs/prepare_data.yaml")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)
    train_cfg = load_yaml(args.train_config)
    prepare_cfg = load_yaml(args.prepare_config)

    bucket = paths_cfg["s3"]["bucket"]
    raw_prefix = paths_cfg["s3"]["raw_prefix"]
    processed_prefix = paths_cfg["s3"]["processed_prefix"]

    raw_dir = Path(paths_cfg["local"]["raw_dir"])
    interim_dir = Path(paths_cfg["local"]["interim_dir"])
    manifest_dir = Path(paths_cfg["local"]["manifests_dir"])

    raw_download_dir = raw_dir / "downloads"
    extracted_dir = interim_dir / "extracted"

    ensure_dir(raw_download_dir)
    ensure_dir(extracted_dir)
    ensure_dir(manifest_dir)

    if prepare_cfg["prepare"]["download_from_s3"] and not args.skip_download:
        download_s3_objects(bucket, raw_prefix, raw_download_dir)
    else:
        print("Skipping S3 download.")

    if prepare_cfg["prepare"]["extract_archives"] and not args.skip_extract:
        extract_archives(raw_download_dir, extracted_dir)
    else:
        print("Skipping archive extraction.")

    tables = load_tables(raw_download_dir)
    image_index = build_image_index(extracted_dir)

    train_meta = tables["train_metadata"]
    test_meta = tables["test_metadata"]

    if train_meta is None:
        raise RuntimeError("Training metadata CSV was not detected.")

    if test_meta is None:
        raise RuntimeError("Test metadata CSV was not detected.")

    train_image_manifest = attach_image_paths(train_meta, image_index)
    train_image_manifest["split"] = "train"

    test_image_manifest = attach_image_paths(test_meta, image_index)
    test_image_manifest["split"] = "test"

    image_manifest = pd.concat(
        [train_image_manifest, test_image_manifest],
        ignore_index=True,
        sort=False,
    )

    label_df = build_label_table(tables["ground_truth"])
    lesion_manifest = build_lesion_manifest(image_manifest, label_df=label_df)

    train_manifest = lesion_manifest[lesion_manifest["split"] == "train"].copy()
    test_manifest = lesion_manifest[lesion_manifest["split"] == "test"].copy()

    if prepare_cfg["prepare"]["create_folds"]:
        train_manifest = create_folds(
            train_manifest,
            n_splits=int(prepare_cfg["prepare"]["folds"]),
            seed=int(prepare_cfg["prepare"]["random_seed"]),
        )

    test_manifest["fold"] = -1

    missing_clinical_train = int((train_manifest["clinical_image_path"].fillna("") == "").sum())
    missing_dermoscopy_train = int((train_manifest["dermoscopy_image_path"].fillna("") == "").sum())
    missing_clinical_test = int((test_manifest["clinical_image_path"].fillna("") == "").sum())
    missing_dermoscopy_test = int((test_manifest["dermoscopy_image_path"].fillna("") == "").sum())

    summary = {
        "bucket": bucket,
        "raw_prefix": raw_prefix,
        "train_image_rows": int(len(train_image_manifest)),
        "test_image_rows": int(len(test_image_manifest)),
        "train_lesions": int(len(train_manifest)),
        "test_lesions": int(len(test_manifest)),
        "total_images_found": int(len(image_index)),
        "missing_clinical_train": missing_clinical_train,
        "missing_dermoscopy_train": missing_dermoscopy_train,
        "missing_clinical_test": missing_clinical_test,
        "missing_dermoscopy_test": missing_dermoscopy_test,
        "class_names": CLASS_NAMES,
        "train_columns": list(train_manifest.columns),
        "test_columns": list(test_manifest.columns),
    }

    print("\n" + "=" * 80)
    print("DATA SUMMARY")
    print(json.dumps(summary, indent=2))

    files = save_outputs(
        image_manifest=image_manifest,
        lesion_manifest=lesion_manifest,
        train_manifest=train_manifest,
        test_manifest=test_manifest,
        summary=summary,
        manifest_dir=manifest_dir,
        prepare_cfg=prepare_cfg,
    )

    if prepare_cfg["prepare"]["upload_manifests_to_s3"]:
        upload_manifests_to_s3(files, bucket, processed_prefix)

    if args.use_wandb:
        log_to_wandb(
            files=files,
            summary=summary,
            train_manifest=train_manifest,
            test_manifest=test_manifest,
            paths_cfg=paths_cfg,
            prepare_cfg=prepare_cfg,
        )


if __name__ == "__main__":
    main()
