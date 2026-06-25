import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from isic_milk10k.constants import CLASS_NAMES


def f1_binary(y_true, y_pred, eps=1e-9):
    y_true = y_true.astype(np.float32)
    y_pred = y_pred.astype(np.float32)

    tp = float((y_true * y_pred).sum())
    fp = float(((1.0 - y_true) * y_pred).sum())
    fn = float((y_true * (1.0 - y_pred)).sum())

    return (2.0 * tp) / (2.0 * tp + fp + fn + eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.001)
    ap.add_argument("--min-thr", type=float, default=0.001)
    ap.add_argument("--max-thr", type=float, default=0.999)
    args = ap.parse_args()

    df = pd.read_csv(args.oof)

    rows = []
    f1_at_05 = []
    f1_best = []

    thresholds = np.arange(args.min_thr, args.max_thr + 1e-12, args.step)

    for c in CLASS_NAMES:
        prob_col = c
        target_col = f"target_{c}"

        if prob_col not in df.columns:
            raise ValueError(f"Missing probability column: {prob_col}")
        if target_col not in df.columns:
            raise ValueError(f"Missing target column: {target_col}")

        p = df[prob_col].values.astype(np.float32)
        y = df[target_col].values.astype(np.float32)

        base_pred = (p >= 0.5).astype(np.float32)
        base_f1 = f1_binary(y, base_pred)

        best_thr = 0.5
        best_f1 = base_f1
        best_pred_count = int(base_pred.sum())

        for thr in thresholds:
            pred = (p >= thr).astype(np.float32)
            f1 = f1_binary(y, pred)

            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
                best_pred_count = int(pred.sum())

        scale_to_server_05 = 0.5 / best_thr

        rows.append({
            "class": c,
            "positive_count": int(y.sum()),
            "f1_at_0p5": base_f1,
            "pred_count_at_0p5": int(base_pred.sum()),
            "best_threshold": best_thr,
            "best_f1": best_f1,
            "pred_count_at_best": best_pred_count,
            "scale_to_server_0p5": scale_to_server_05,
            "max_prob": float(p.max()),
            "mean_prob": float(p.mean()),
        })

        f1_at_05.append(base_f1)
        f1_best.append(best_f1)

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print("Saved:", args.out)
    print()
    print(out.to_string(index=False))
    print()
    print(f"Macro F1 at 0.5:  {float(np.mean(f1_at_05)):.6f}")
    print(f"Macro F1 best-thr: {float(np.mean(f1_best)):.6f}")


if __name__ == "__main__":
    main()
