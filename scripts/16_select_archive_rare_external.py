import re
import pandas as pd
from pathlib import Path

META = Path("/mnt/data_storage/isic_external/metadata/ISIC_metadata.parquet")
OUT = Path("/mnt/data_storage/isic_external/manifests/archive_rare_selected.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC",
]

df = pd.read_parquet(META)

dx_cols = ["diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4", "diagnosis_5"]
dx_cols = [c for c in dx_cols if c in df.columns]

df["dx_text"] = (
    df[dx_cols]
    .fillna("")
    .astype(str)
    .agg(" | ".join, axis=1)
    .str.lower()
)

# Keep useful image types only.
df = df[df["image_type"].isin(["dermoscopic", "clinical: close-up", "clinical: overview", "TBP tile: close-up"])].copy()

def contains_any(text, terms):
    return any(t in text for t in terms)

rows = []

def add_row(r, label, source_rule):
    item = {
        "external_source": "isic_archive",
        "isic_id": r["isic_id"],
        "lesion_id": r.get("lesion_id", None),
        "image_type": r.get("image_type", None),
        "diagnosis_confirm_type": r.get("diagnosis_confirm_type", None),
        "diagnosis_path": " | ".join(str(r.get(c, "")) for c in dx_cols),
        "external_label": label,
        "source_rule": source_rule,
        "s3_key": f"images/{r['isic_id']}.jpg",
        "local_path": f"/mnt/data_storage/isic_external/archive_rare/images/{r['isic_id']}.jpg",
    }

    for c in CLASS_NAMES:
        item[c] = 1.0 if c == label else 0.0
        item[f"mask_{c}"] = 1.0 if c == label else 0.0

    rows.append(item)

for _, r in df.iterrows():
    text = r["dx_text"]

    # INF
    if contains_any(text, [
        "inflammatory or infectious diseases",
        "verruca",
        "molluscum",
        "porokeratosis",
    ]):
        add_row(r, "INF", "archive_inflammatory_infectious")
        continue

    # MAL_OTH: only use clean Kaposi for now.
    if "kaposi sarcoma" in text:
        add_row(r, "MAL_OTH", "archive_kaposi_sarcoma")
        continue

    # DF
    if "dermatofibroma" in text:
        add_row(r, "DF", "archive_dermatofibroma")
        continue

    # VASC
    if contains_any(text, [
        "benign soft tissue proliferations - vascular",
        "hemangioma",
        "angiokeratoma",
        "lymphangioma",
        "pyogenic granuloma",
        "vascular spider",
    ]):
        add_row(r, "VASC", "archive_vascular")
        continue

    # BEN_OTH
    if contains_any(text, [
        "benign - other",
        "scar",
        "fibroepithelial polyp",
        "neurofibroma",
        "infundibular or epidermal cyst",
        "trichilemmal",
        "sebaceous hyperplasia",
        "sebaceous adenoma",
        "trichoblastoma",
        "juvenile xanthogranuloma",
        "mastocytosis",
        "angiofibroma",
    ]):
        add_row(r, "BEN_OTH", "archive_benign_other")
        continue

out = pd.DataFrame(rows)

# Drop duplicated image ids.
out = out.drop_duplicates("isic_id").reset_index(drop=True)

out.to_csv(OUT, index=False)

print("Saved:", OUT)
print("Rows:", len(out))
print()
print(out["external_label"].value_counts().to_string())
print()
print(out.groupby(["external_label", "image_type"]).size().to_string())
