import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from isic_milk10k.constants import CLASS_NAMES


def norm_col(x):
    return str(x).lower().replace(" ", "").replace("-", "_")


def find_col(df, candidates):
    col_map = {norm_col(c): c for c in df.columns}
    for cand in candidates:
        key = norm_col(cand)
        if key in col_map:
            return col_map[key]
    return None


def pred_col(df, c):
    return find_col(df, [
        c, f"pred_{c}", f"prob_{c}", f"proba_{c}", f"p_{c}",
        f"{c}_pred", f"{c}_prob", f"{c}_proba", f"{c}_p",
        f"logit_{c}", f"{c}_logit",
    ])


def target_col(df, c):
    return find_col(df, [
        f"target_{c}", f"true_{c}", f"label_{c}", f"y_{c}",
        f"{c}_target", f"{c}_true", f"{c}_label", f"{c}_y",
    ])


def sigmoid(x):
    x = np.clip(x.astype(np.float32), -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def load_oof(path, name):
    df = pd.read_csv(path)

    if "lesion" not in df.columns:
        if "lesion_id" in df.columns:
            df["lesion"] = df["lesion_id"].astype(str)
        else:
            raise ValueError(f"{name} missing lesion/lesion_id")

    df["lesion"] = df["lesion"].astype(str)
    df = df.sort_values("lesion").reset_index(drop=True)

    pcs, tcs = [], []
    for c in CLASS_NAMES:
        pc = pred_col(df, c)
        tc = target_col(df, c)
        if pc is None:
            raise ValueError(f"{name} missing pred col for {c}. Columns: {list(df.columns)}")
        if tc is None:
            raise ValueError(f"{name} missing target col for {c}. Columns: {list(df.columns)}")
        pcs.append(pc)
        tcs.append(tc)

    probs = df[pcs].values.astype(np.float32)
    if probs.min() < 0 or probs.max() > 1 or any("logit" in str(x).lower() for x in pcs):
        probs = sigmoid(probs)

    probs = np.clip(probs, 0, 1)
    targets = (df[tcs].values.astype(np.float32) > 0.5).astype(np.float32)

    return df["lesion"].tolist(), probs, targets


def f1_binary(y, p, thr):
    pred = (p >= thr).astype(np.float32)
    tp = float((y * pred).sum())
    fp = float(((1 - y) * pred).sum())
    fn = float((y * (1 - pred)).sum())
    return (2 * tp) / (2 * tp + fp + fn + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0-oof", required=True)
    ap.add_argument("--conv-oof", required=True)
    ap.add_argument("--swin-oof", required=True)
    ap.add_argument("--ext-oof", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-ext", type=float, default=0.47)
    ap.add_argument("--w-swin", type=float, default=0.06)
    ap.add_argument("--w-conv", type=float, default=0.19)
    ap.add_argument("--w-b0", type=float, default=0.28)
    args = ap.parse_args()

    lesions, p_b0, y = load_oof(args.b0_oof, "b0")
    lesions2, p_conv, y2 = load_oof(args.conv_oof, "conv")
    lesions3, p_swin, y3 = load_oof(args.swin_oof, "swin")
    lesions4, p_ext, y4 = load_oof(args.ext_oof, "ext")

    assert lesions2 == lesions and lesions3 == lesions and lesions4 == lesions
    assert np.allclose(y2, y) and np.allclose(y3, y) and np.allclose(y4, y)

    p = args.w_ext*p_ext + args.w_swin*p_swin + args.w_conv*p_conv + args.w_b0*p_b0
    p = np.clip(p, 0, 1)

    out = pd.DataFrame({"lesion": lesions, "lesion_id": lesions})
    for i, c in enumerate(CLASS_NAMES):
        out[c] = p[:, i]
        out[f"target_{c}"] = y[:, i]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.8f")

    print("Saved:", args.out)
    print("Shape:", out.shape)

    f1s = []
    print("\nF1 at threshold 0.5:")
    for i, c in enumerate(CLASS_NAMES):
        f = f1_binary(y[:, i], p[:, i], 0.5)
        f1s.append(f)
        print(f"{c:8s} {f:.6f}")
    print("Macro F1:", float(np.mean(f1s)))


if __name__ == "__main__":
    main()
