import argparse
import os
from pathlib import Path

import boto3
import yaml
import wandb


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def list_s3_objects(bucket: str, prefix: str):
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")

    objects = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            objects.append(
                {
                    "key": obj["Key"],
                    "size_mb": round(obj["Size"] / (1024 * 1024), 3),
                    "last_modified": str(obj["LastModified"]),
                }
            )

    return objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--use-wandb", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.paths)

    bucket = cfg["s3"]["bucket"]
    raw_prefix = cfg["s3"]["raw_prefix"]

    objects = list_s3_objects(bucket=bucket, prefix=raw_prefix)

    print(f"\nBucket: s3://{bucket}/{raw_prefix}")
    print(f"Objects found: {len(objects)}\n")

    total_size_mb = 0.0
    for obj in objects:
        total_size_mb += obj["size_mb"]
        print(f'{obj["key"]} | {obj["size_mb"]} MB')

    expected_keywords = [
        "train",
        "test",
        "metadata",
        "ground",
        "supplemental",
    ]

    found_keys_lower = " ".join([obj["key"].lower() for obj in objects])
    missing_keywords = [kw for kw in expected_keywords if kw not in found_keys_lower]

    summary = {
        "bucket": bucket,
        "raw_prefix": raw_prefix,
        "num_objects": len(objects),
        "total_size_mb": round(total_size_mb, 3),
        "missing_expected_keywords": missing_keywords,
    }

    print("\nSummary:")
    print(summary)

    if args.use_wandb:
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", cfg["project"]["name"]),
            entity=os.environ.get("WANDB_ENTITY"),
            name="00_check_s3",
            job_type="data_check",
            config=summary,
        )

        table = wandb.Table(columns=["key", "size_mb", "last_modified"])
        for obj in objects:
            table.add_data(obj["key"], obj["size_mb"], obj["last_modified"])

        wandb.log(
            {
                "s3/num_objects": len(objects),
                "s3/total_size_mb": round(total_size_mb, 3),
                "s3/files": table,
            }
        )

        run.finish()


if __name__ == "__main__":
    main()
