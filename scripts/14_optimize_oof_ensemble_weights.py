import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

CLASS_NAMES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC",
]


def load_oof(path, prefix):
    df = pd.read_csv(path)
    prob_cols = [f"prob_{c}" for c in CLASS_NAMES]
    target_cols = [f"target_{c}" for c in CLASS_NAMES]

    out = df[["lesion"] + prob_cols + target_cols].copy()
    out = out.rename(columns={f"prob_{c}": f"{prefix}_{c}" for c in CLASS_NAMES})
    return out


def macro_f1_at_05(y_true, y_prob):
    scores = []
    for i in range(y_true.shape[1]):
        pred = (y_prob[:, i] >= 0.5).astype(int)
        scores.append(f1_score(y_true[:, i].astype(int), pred, zero_division=0))
    return float(np.mean(scores)), scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b0-oof", required=True)
    parser.add_argument("--conv-oof", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    b0 = load_oof(args.b0_oof, "b0")
    conv = load_oof(args.conv_oof, "conv")

    df = conv.merge(b0, on="lesion", suffixes=("", "_b0target"))

    target_cols = [f"target_{c}" for c in CLASS_NAMES]
    y_true = df[target_cols].values.astype(float)

    rows = []

    for w_conv in np.arange(0.00, 1.0001, 0.01):
        w_b0 = 1.0 - w_conv

        y_prob = []
        for c in CLASS_NAMES:
            p = w_conv * df[f"conv_{c}"].values + w_b0 * df[f"b0_{c}"].values
            y_prob.append(p)
        y_prob = np.stack(y_prob, axis=1)

        macro, per_class = macro_f1_at_05(y_true, y_prob)

        row = {
            "w_conv": round(float(w_conv), 2),
            "w_b0": round(float(w_b0), 2),
            "macro_f1": macro,
        }
        for c, s in zip(CLASS_NAMES, per_class):
            row[f"f1_{c}"] = s
        rows.append(row)

    result = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    print(result.head(20).to_string(index=False))
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
