import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEWithLogitsLoss(nn.Module):
    """
    BCEWithLogits loss with per-class masks.

    mask == 1: include this label in loss
    mask == 0: ignore this label in loss
    """

    def __init__(self, pos_weight=None):
        super().__init__()
        self.uses_target_masks = True
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits, targets, masks=None):
        targets = targets.float()

        loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )

        if masks is None:
            return loss.mean()

        masks = masks.float()
        loss = loss * masks
        denom = masks.sum().clamp_min(1.0)
        return loss.sum() / denom


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label classification.

    Good default for severe positive-negative imbalance:
    gamma_neg > gamma_pos downweights easy negatives more aggressively.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        pos_weight=None,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        targets = targets.float()

        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        loss_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        loss_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))

        if self.pos_weight is not None:
            loss_pos = loss_pos * self.pos_weight.view(1, -1)

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt_pos = xs_pos * targets
            pt_neg = xs_neg * (1.0 - targets)
            pt = pt_pos + pt_neg

            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            focal_weight = torch.pow(1.0 - pt, gamma)

            loss_pos = loss_pos * focal_weight
            loss_neg = loss_neg * focal_weight

        loss = loss_pos + loss_neg
        return -loss.mean()


def build_loss(loss_name, pos_weight=None):
    loss_name = str(loss_name).lower()

    if loss_name in {"bce", "bce_with_logits", "bcewithlogits"}:
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if loss_name in {"masked_bce", "masked_bce_with_logits", "masked_bcewithlogits"}:
        return MaskedBCEWithLogitsLoss(pos_weight=pos_weight)

    if loss_name in {"asymmetric", "asymmetric_loss", "asl"}:
        return AsymmetricLoss(
            gamma_neg=4.0,
            gamma_pos=1.0,
            clip=0.05,
            pos_weight=pos_weight,
        )

    if loss_name in {"focal", "focal_loss"}:
        return FocalLossWithLogits(pos_weight=pos_weight)

    raise ValueError(f"Unknown loss: {loss_name}")


class FocalLossWithLogits(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight=None, eps: float = 1e-8):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        loss = bce * torch.pow(1.0 - pt, self.gamma)
        return loss.mean()


def build_criterion(loss_name="bce_with_logits", pos_weight=None, **kwargs):
    """
    Backward-compatible wrapper for train_fold.py.
    """
    if isinstance(loss_name, dict):
        if "training" in loss_name:
            loss_name = loss_name["training"].get("loss", "bce_with_logits")
        else:
            loss_name = loss_name.get("loss", "bce_with_logits")

    return build_loss(loss_name, pos_weight=pos_weight)
