from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftF1Loss(nn.Module):
    def __init__(self, num_classes: int = 4, eps: float = 1e-7) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        soft_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        if soft_target is not None:
            one_hot = soft_target.to(device=logits.device, dtype=probs.dtype)
        else:
            one_hot = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).to(dtype=probs.dtype)
        if mask is not None:
            mask = mask.to(device=logits.device, dtype=probs.dtype).unsqueeze(1)
            probs = probs * mask
            one_hot = one_hot * mask
        dims = (0, 2, 3)
        tp = (probs * one_hot).sum(dim=dims)
        fp = (probs * (1.0 - one_hot)).sum(dim=dims)
        fn = ((1.0 - probs) * one_hot).sum(dim=dims)
        f1 = (2.0 * tp + self.eps) / (2.0 * tp + fp + fn + self.eps)
        return 1.0 - f1.mean()
