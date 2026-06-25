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


def macro_f1(y_true, probs, threshold=0.5):
    pred = (probs >= threshold).astype(np.float32)
    f1s = [f1_binary(y_true[:, i], pred[:, i]) for i in range(y_true.shape[1])]
    return float(np.mean(f1s)), f1s


def norm_col(x):
    return str(x).lower().replace(" ", "").replace("-", "_")


def find_col(df, candidates):
    col_map = {norm_col(c): c for c in df.columns}
    for cand in candidates:
        key = norm_col(cand)
        if key in col_map:
            return col_map[key]
    return None


def find_prediction_col(df, cls):
    candidates = [
        cls,
        f"pred_{cls}",
        f"prob_{cls}",
        f"proba_{cls}",
        f"p_{cls}",
        f"oof_{cls}",
        f"{cls}_pred",
        f"{cls}_prob",
        f"{cls}_proba",
        f"{cls}_p",
        f"{cls}_oof",
        f"logit_{cls}",
        f"{cls}_logit",
    ]
    return find_col(df, candidates)


def find_target_col(df, cls):
    candidates = [
        f"target_{cls}",
        f"true_{cls}",
        f"label_{cls}",
        f"y_{cls}",
        f"{cls}_target",
        f"{cls}_true",
        f"{cls}_label",
        f"{cls}_y",
    ]
    return find_col(df, candidates)


def sigmoid_np(x):
    x = np.clip(x.astype(np.float32), -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def load_oof(path, name):
    df = pd.read_csv(path)

    if "lesion" not in df.columns:
        if "lesion_id" in df.columns:
            df["lesion"] = df["lesion_id"].astype(str)
        elif "image" in df.columns:
            df["lesion"] = df["image"].astype(str)
        elif "sample_id" in df.columns:
            df["lesion"] = df["sample_id"].astype(str)
        else:
            raise ValueError(
                f"{name} has no lesion/lesion_id/image/sample_id column: {path}\n"
                f"Columns: {list(df.columns)}"
            )

    df["lesion"] = df["lesion"].astype(str)
    df = df.sort_values("lesion").reset_index(drop=True)

    pred_cols = {}
    target_cols = {}

    missing_preds = []
    missing_targets = []

    for c in CLASS_NAMES:
        pc = find_prediction_col(df, c)
        tc = find_target_col(df, c)

        if pc is None:
            missing_preds.append(c)
        else:
            pred_cols[c] = pc

        if tc is None:
            missing_targets.append(c)
        else:
            target_cols[c] = tc

    if missing_preds:
        raise ValueError(
            f"{name} missing prediction columns for {missing_preds}: {path}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    if missing_targets:
        raise ValueError(
            f"{name} missing target columns for {missing_targets}: {path}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    print(f"\n{name} column mapping:")
    for c in CLASS_NAMES:
        print(f"  {c:8s} pred={pred_cols[c]} target={target_cols[c]}")

    probs = df[[pred_cols[c] for c in CLASS_NAMES]].values.astype(np.float32)

    # If columns are logits rather than probabilities, convert.
    pred_col_names = [str(pred_cols[c]).lower() for c in CLASS_NAMES]
    if any("logit" in x for x in pred_col_names) or probs.min() < 0.0 or probs.max() > 1.0:
        print(f"{name}: detected logits/out-of-range predictions; applying sigmoid.")
        probs = sigmoid_np(probs)

    probs = np.clip(probs, 0.0, 1.0)
    targets = df[[target_cols[c] for c in CLASS_NAMES]].values.astype(np.float32)
    targets = (targets > 0.5).astype(np.float32)
    lesions = df["lesion"].tolist()

    return df, lesions, probs, targets



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0-oof", required=True)
    ap.add_argument("--conv-oof", required=True)
    ap.add_argument("--swin-oof", required=True)
    ap.add_argument("--ext-oof", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.02)
    args = ap.parse_args()

    b0_df, lesions, p_b0, y = load_oof(args.b0_oof, "b0")
    conv_df, conv_lesions, p_conv, y_conv = load_oof(args.conv_oof, "conv")
    swin_df, swin_lesions, p_swin, y_swin = load_oof(args.swin_oof, "swin")
    ext_df, ext_lesions, p_ext, y_ext = load_oof(args.ext_oof, "ext")

    for name, other_lesions in [
        ("conv", conv_lesions),
        ("swin", swin_lesions),
        ("ext", ext_lesions),
    ]:
        if other_lesions != lesions:
            raise ValueError(f"Lesion order mismatch for {name}")

    for name, other_y in [
        ("conv", y_conv),
        ("swin", y_swin),
        ("ext", y_ext),
    ]:
        if not np.allclose(other_y, y):
            raise ValueError(f"Target mismatch for {name}")

    n = int(round(1.0 / args.step))
    rows = []

    best = None

    for i_ext in range(n + 1):
        w_ext = i_ext / n
        for i_swin in range(n + 1 - i_ext):
            w_swin = i_swin / n
            for i_conv in range(n + 1 - i_ext - i_swin):
                w_conv = i_conv / n
                i_b0 = n - i_ext - i_swin - i_conv
                w_b0 = i_b0 / n

                probs = (
                    w_ext * p_ext
                    + w_swin * p_swin
                    + w_conv * p_conv
                    + w_b0 * p_b0
                )

                score, f1s = macro_f1(y, probs, threshold=0.5)

                row = {
                    "macro_f1": score,
                    "w_ext": w_ext,
                    "w_swin": w_swin,
                    "w_conv": w_conv,
                    "w_b0": w_b0,
                }
                for c, f in zip(CLASS_NAMES, f1s):
                    row[f"f1_{c}"] = f

                rows.append(row)

                if best is None or score > best["macro_f1"]:
                    best = row
                    print(
                        "New best:",
                        f"macro_f1={score:.6f}",
                        f"w_ext={w_ext:.2f}",
                        f"w_swin={w_swin:.2f}",
                        f"w_conv={w_conv:.2f}",
                        f"w_b0={w_b0:.2f}",
                        flush=True,
                    )

    out = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print("\nSaved:", args.out)
    print("\nTop 20:")
    print(out.head(20).to_string(index=False))

    print("\nBest:")
    print(out.iloc[0].to_string())


if __name__ == "__main__":
    main()
