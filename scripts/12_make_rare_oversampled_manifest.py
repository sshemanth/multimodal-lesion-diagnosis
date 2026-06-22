import argparse
from pathlib import Path

import pandas as pd

CLASS_NAMES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC",
]

REPEAT_MAP = {
    "MAL_OTH": 16,
    "BEN_OTH": 8,
    "INF": 8,
    "DF": 5,
    "VASC": 3,
}


def row_repeat(row):
    repeat = 1
    for cls, r in REPEAT_MAP.items():
        if cls in row.index and float(row[cls]) >= 0.5:
            repeat = max(repeat, r)
    return repeat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    if "fold" not in df.columns:
        raise RuntimeError("Manifest must contain fold column.")

    val_df = df[df["fold"] == args.fold].copy()
    train_df = df[df["fold"] != args.fold].copy()

    rows = []
    for _, row in train_df.iterrows():
        repeat = row_repeat(row)
        rows.append(row.copy())

        for i in range(repeat - 1):
            dup = row.copy()
            dup["_oversampled"] = 1
            dup["_oversample_copy"] = i + 1
            rows.append(dup)

    train_os = pd.DataFrame(rows)

    if "_oversampled" not in train_os.columns:
        train_os["_oversampled"] = 0
    if "_oversample_copy" not in train_os.columns:
        train_os["_oversample_copy"] = 0

    val_df["_oversampled"] = 0
    val_df["_oversample_copy"] = 0

    out = pd.concat([train_os, val_df], axis=0, ignore_index=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print("Input rows:", len(df))
    print("Train rows original:", len(train_df))
    print("Val rows:", len(val_df))
    print("Output rows:", len(out))
    print("Added rows:", len(out) - len(df))

    print("\nOriginal training positives:")
    print(train_df[CLASS_NAMES].sum().sort_values())

    print("\nOversampled training positives:")
    print(train_os[CLASS_NAMES].sum().sort_values())

    print("\nSaved:", args.output)


if __name__ == "__main__":
    main()
