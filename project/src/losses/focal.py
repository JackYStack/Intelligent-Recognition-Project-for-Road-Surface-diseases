from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MulticlassFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: list[float] | None = None, reduction: str = "mean") -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        soft_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if soft_target is not None:
            log_probs = F.log_softmax(logits, dim=1)
            probs = log_probs.exp()
            loss = -((1.0 - probs).pow(self.gamma) * soft_target.to(dtype=logits.dtype) * log_probs)
            if self.alpha is not None:
                alpha = self.alpha.to(device=logits.device, dtype=logits.dtype).view(1, -1, 1, 1)
                loss = loss * alpha
            loss = loss.sum(dim=1)
        else:
            ce = F.cross_entropy(logits, target, reduction="none")
            pt = torch.exp(-ce)
            loss = (1.0 - pt).pow(self.gamma) * ce
            if self.alpha is not None:
                alpha = self.alpha.to(device=logits.device, dtype=logits.dtype)
                loss = loss * alpha[target]
        if mask is not None:
            mask = mask.to(device=logits.device, dtype=loss.dtype)
            return (loss * mask).sum() / mask.sum().clamp_min(1.0)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
