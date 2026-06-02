from __future__ import annotations

import torch
import torch.nn as nn


class OrdinalExpectationLoss(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.register_buffer("class_values", torch.arange(num_classes, dtype=torch.float32))

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        soft_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        values = self.class_values.to(device=logits.device, dtype=logits.dtype).view(1, -1, 1, 1)
        expected = (probs * values).sum(dim=1)
        if soft_target is not None:
            target_value = (soft_target.to(device=logits.device, dtype=logits.dtype) * values).sum(dim=1)
        else:
            target_value = target.to(device=logits.device, dtype=logits.dtype)
        loss = (expected - target_value) ** 2
        if mask is not None:
            mask = mask.to(device=logits.device, dtype=logits.dtype)
            return (loss * mask).sum() / mask.sum().clamp_min(1.0)
        return torch.mean(loss)
