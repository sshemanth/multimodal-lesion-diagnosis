from pathlib import Path
import pandas as pd

CLASS_NAMES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC",
]

OUT = Path("/mnt/data_storage/isic_external/manifests/external_masked_isic2019_archive_rare.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

rows = []

# -------------------------
# ISIC 2019 clean labels
# -------------------------
gt_path = Path("/mnt/data_storage/isic_external/isic2019/ISIC_2019_Training_GroundTruth.csv")
meta_path = Path("/mnt/data_storage/isic_external/isic2019/ISIC_2019_Training_Metadata.csv")
img_root = Path("/mnt/data_storage/isic_external/isic2019/images")

gt = pd.read_csv(gt_path)
meta = pd.read_csv(meta_path)

df = gt.merge(meta, on="image", how="left")

map_2019 = {
    "MEL": "MEL",
    "NV": "NV",
    "BCC": "BCC",
    "AK": "AKIEC",
    "BKL": "BKL",
    "DF": "DF",
    "VASC": "VASC",
    "SCC": "SCCKA",
}

for _, r in df.iterrows():
    image_id = str(r["image"])
    local_path = img_root / f"{image_id}.jpg"

    if not local_path.exists():
        # Some zips extract directly or under nested folders; try recursive fallback.
        found = list(img_root.rglob(f"{image_id}.jpg"))
        if found:
            local_path = found[0]
        else:
            continue

    item = {
        "sample_id": f"isic2019_{image_id}",
        "external_source": "isic2019",
        "lesion_id": r.get("lesion_id", image_id),
        "clinical_path": str(local_path),
        "derm_path": str(local_path),
        "image_path": str(local_path),
        "image_type": "dermoscopic",
        "age_approx": r.get("age_approx", None),
        "sex": r.get("sex", None),
        "anatom_site_general": r.get("anatom_site_general", None),
    }

    for c in CLASS_NAMES:
        item[c] = 0.0
        item[f"mask_{c}"] = 0.0

    for src_label, target_label in map_2019.items():
        item[f"mask_{target_label}"] = 1.0
        item[target_label] = float(r[src_label])

    rows.append(item)

# -------------------------
# Archive rare selected labels
# -------------------------
rare_path = Path("/mnt/data_storage/isic_external/manifests/archive_rare_selected.csv")
rare = pd.read_csv(rare_path)

for _, r in rare.iterrows():
    local_path = Path(str(r["local_path"]))
    if not local_path.exists() or local_path.stat().st_size == 0:
        continue

    label = str(r["external_label"])

    item = {
        "sample_id": f"archive_{r['isic_id']}",
        "external_source": "isic_archive_rare",
        "lesion_id": r.get("lesion_id", r["isic_id"]),
        "clinical_path": str(local_path),
        "derm_path": str(local_path),
        "image_path": str(local_path),
        "image_type": r.get("image_type", None),
        "age_approx": None,
        "sex": None,
        "anatom_site_general": None,
    }

    for c in CLASS_NAMES:
        item[c] = 0.0
        item[f"mask_{c}"] = 0.0

    item[label] = 1.0
    item[f"mask_{label}"] = 1.0

    rows.append(item)

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)

print("Saved:", OUT)
print("Shape:", out.shape)

print("\nSource counts:")
print(out["external_source"].value_counts().to_string())

print("\nPositive label counts:")
for c in CLASS_NAMES:
    print(f"{c:8s}", int(out[c].sum()), "masked", int(out[f"mask_{c}"].sum()))

print("\nColumns:")
print(out.columns.tolist())
