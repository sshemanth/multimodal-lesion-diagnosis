import shutil
import sys
from pathlib import Path

import boto3
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from isic_milk10k.constants import CLASS_NAMES


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def copy_pair(row, out_root, split):
    lesion = row["lesion"]

    clinical_src = Path(row["clinical_image_path"])
    derm_src = Path(row["dermoscopy_image_path"])

    clinical_ext = clinical_src.suffix.lower()
    derm_ext = derm_src.suffix.lower()

    clinical_rel = Path("images") / split / "clinical" / f"{lesion}{clinical_ext}"
    derm_rel = Path("images") / split / "dermoscopy" / f"{lesion}{derm_ext}"

    clinical_dst = out_root / clinical_rel
    derm_dst = out_root / derm_rel

    ensure_dir(clinical_dst.parent)
    ensure_dir(derm_dst.parent)

    shutil.copy2(clinical_src, clinical_dst)
    shutil.copy2(derm_src, derm_dst)

    return str(clinical_rel), str(derm_rel)


def rewrite_manifest(input_path, output_path, out_root, split):
    df = pd.read_csv(input_path)

    new_clinical = []
    new_derm = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"copy {split}"):
        clinical_rel, derm_rel = copy_pair(row, out_root, split)
        new_clinical.append(clinical_rel)
        new_derm.append(derm_rel)

    df["clinical_image_path"] = new_clinical
    df["dermoscopy_image_path"] = new_derm

    ensure_dir(Path(output_path).parent)
    df.to_csv(output_path, index=False)
    return df


def upload_dir(local_dir, bucket, prefix):
    s3 = boto3.client("s3")
    local_dir = Path(local_dir)

    for path in tqdm(list(local_dir.rglob("*")), desc="upload"):
        if path.is_file():
            rel = path.relative_to(local_dir).as_posix()
            key = f"{prefix.rstrip('/')}/{rel}"
            s3.upload_file(str(path), bucket, key)


def main():
    paths_cfg = load_yaml("configs/paths.yaml")

    bucket = paths_cfg["s3"]["bucket"]
    prefix = "processed/sagemaker_dataset"

    out_root = Path("data/processed/sagemaker_dataset")
    manifest_out = out_root / "manifests"
    ensure_dir(manifest_out)

    train_in = Path("data/manifests/train_features_manifest.csv")
    test_in = Path("data/manifests/test_features_manifest.csv")
    schema_in = Path("data/manifests/metadata_schema.json")

    train_out = manifest_out / "train_features_manifest.csv"
    test_out = manifest_out / "test_features_manifest.csv"
    schema_out = manifest_out / "metadata_schema.json"

    train_df = rewrite_manifest(train_in, train_out, out_root, split="train")
    test_df = rewrite_manifest(test_in, test_out, out_root, split="test")

    shutil.copy2(schema_in, schema_out)

    print("Train portable manifest:", train_df.shape)
    print("Test portable manifest:", test_df.shape)
    print("Uploading to S3...")

    upload_dir(out_root, bucket, prefix)

    print(f"Done: s3://{bucket}/{prefix}/")


if __name__ == "__main__":
    main()
