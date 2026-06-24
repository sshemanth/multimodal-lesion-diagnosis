import subprocess
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

MANIFEST = Path("/mnt/data_storage/isic_external/manifests/archive_rare_selected.csv")
OUT_DIR = Path("/mnt/data_storage/isic_external/archive_rare/images")
LOG_DIR = Path("/mnt/data_storage/isic_external/logs")

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST).drop_duplicates("isic_id").reset_index(drop=True)

print(f"Images to download: {len(df)}")

def download_one(row):
    isic_id = str(row["isic_id"])
    s3_key = str(row["s3_key"])
    local_path = Path(str(row["local_path"]))

    local_path.parent.mkdir(parents=True, exist_ok=True)

    if local_path.exists() and local_path.stat().st_size > 0:
        return {
            "isic_id": isic_id,
            "status": "exists",
            "local_path": str(local_path),
        }

    cmd = [
        "aws", "s3", "cp",
        "--no-sign-request",
        "--only-show-errors",
        f"s3://isic-archive/{s3_key}",
        str(local_path),
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode == 0 and local_path.exists() and local_path.stat().st_size > 0:
        return {
            "isic_id": isic_id,
            "status": "downloaded",
            "local_path": str(local_path),
        }

    if local_path.exists() and local_path.stat().st_size == 0:
        local_path.unlink()

    return {
        "isic_id": isic_id,
        "status": "failed",
        "local_path": str(local_path),
        "error": result.stderr.strip()[:500],
    }

results = []

with ThreadPoolExecutor(max_workers=24) as executor:
    futures = [executor.submit(download_one, row) for _, row in df.iterrows()]

    for i, future in enumerate(as_completed(futures), 1):
        item = future.result()
        results.append(item)

        if i % 100 == 0 or i == len(futures):
            print(f"{i}/{len(futures)} complete")

status = pd.DataFrame(results)
status_path = LOG_DIR / "archive_rare_download_status.csv"
status.to_csv(status_path, index=False)

print("\nSaved status:", status_path)
print("\nStatus counts:")
print(status["status"].value_counts().to_string())

print("\nDownloaded/available image files:")
count = subprocess.check_output(
    "find /mnt/data_storage/isic_external/archive_rare/images -type f | wc -l",
    shell=True,
    text=True,
).strip()
print(count)
