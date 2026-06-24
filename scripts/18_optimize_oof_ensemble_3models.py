import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

from isic_milk10k.constants import CLASS_NAMES


def read_oof(path, prefix):
    df = pd.read_csv(path)
    key = "lesion" if "lesion" in df.columns else "lesion_id"

    keep = [key]
    rename = {key: "lesion_id"}

    for c in CLASS_NAMES:
        pcol = f"prob_{c}"
        tcol = f"target_{c}"
        if pcol in df.columns:
            keep.append(pcol)
            rename[pcol] = f"{prefix}_{c}"
        elif c in df.columns:
            keep.append(c)
            rename[c] = f"{prefix}_{c}"
        else:
            raise ValueError(f"Missing probability column for {c} in {path}")

        if tcol in df.columns and f"target_{c}" not in rename.values():
            keep.append(tcol)
            rename[tcol] = f"target_{c}"

    out = df[keep].rename(columns=rename)
    return out


def macro_f1(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    scores = []
    for i in range(y_true.shape[1]):
        scores.append(f1_score(y_true[:, i], y_pred[:, i], zero_division=0))
    return float(np.mean(scores)), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0-oof", required=True)
    ap.add_argument("--conv-oof", required=True)
    ap.add_argument("--swin-oof", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.01)
    args = ap.parse_args()

    b0 = read_oof(args.b0_oof, "b0")
    conv = read_oof(args.conv_oof, "conv")
    swin = read_oof(args.swin_oof, "swin")

    df = conv.merge(b0, on="lesion_id").merge(swin, on="lesion_id")

    target_cols = [f"target_{c}" for c in CLASS_NAMES]
    missing_targets = [c for c in target_cols if c not in df.columns]
    if missing_targets:
        # Try taking targets from original OOF files if merge suffix issue occurred.
        raise ValueError(f"Missing target columns: {missing_targets}")

    y_true = df[target_cols].to_numpy(dtype=int)

    conv_p = df[[f"conv_{c}" for c in CLASS_NAMES]].to_numpy(float)
    b0_p = df[[f"b0_{c}" for c in CLASS_NAMES]].to_numpy(float)
    swin_p = df[[f"swin_{c}" for c in CLASS_NAMES]].to_numpy(float)

    rows = []
    step = args.step
    grid = np.arange(0.0, 1.0 + 1e-9, step)

    for w_swin in grid:
        for w_conv in grid:
            w_b0 = 1.0 - w_swin - w_conv
            if w_b0 < -1e-9:
                continue

            w_b0 = max(0.0, w_b0)
            prob = w_swin * swin_p + w_conv * conv_p + w_b0 * b0_p
            score, per_class = macro_f1(y_true, prob, 0.5)

            row = {
                "w_swin": round(float(w_swin), 4),
                "w_conv": round(float(w_conv), 4),
                "w_b0": round(float(w_b0), 4),
                "macro_f1": score,
            }
            for c, s in zip(CLASS_NAMES, per_class):
                row[f"f1_{c}"] = s
            rows.append(row)

    out = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    out.to_csv(args.out, index=False)

    print(out.head(30).to_string(index=False))
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
