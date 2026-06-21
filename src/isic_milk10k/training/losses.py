import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLossWithLogits(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, pos_weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )

        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = bce * ((1.0 - pt) ** self.gamma)

        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            focal = alpha_t * focal

        if self.reduction == "mean":
            return focal.mean()

        if self.reduction == "sum":
            return focal.sum()

        return focal


def build_criterion(loss_name, pos_weight=None):
    loss_name = str(loss_name).lower()

    if loss_name == "bce_with_logits":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if loss_name == "focal":
        return FocalLossWithLogits(pos_weight=pos_weight)

    raise ValueError(f"Unsupported loss: {loss_name}")
