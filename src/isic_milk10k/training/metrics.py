import numpy as np
import torch


def sigmoid_np(logits):
    return 1.0 / (1.0 + np.exp(-logits))


def multilabel_f1_from_logits(logits, targets, threshold=0.5, eps=1e-8):
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()

    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    probs = sigmoid_np(logits)
    preds = (probs >= threshold).astype(np.float32)
    targets = targets.astype(np.float32)

    tp = (preds * targets).sum(axis=0)
    fp = (preds * (1.0 - targets)).sum(axis=0)
    fn = ((1.0 - preds) * targets).sum(axis=0)

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)

    macro_f1 = float(np.mean(f1))

    micro_tp = float(tp.sum())
    micro_fp = float(fp.sum())
    micro_fn = float(fn.sum())

    micro_precision = micro_tp / (micro_tp + micro_fp + eps)
    micro_recall = micro_tp / (micro_tp + micro_fn + eps)
    micro_f1 = 2.0 * micro_precision * micro_recall / (micro_precision + micro_recall + eps)

    return {
        "macro_f1": macro_f1,
        "micro_f1": float(micro_f1),
        "class_f1": f1.tolist(),
        "class_precision": precision.tolist(),
        "class_recall": recall.tolist(),
    }
