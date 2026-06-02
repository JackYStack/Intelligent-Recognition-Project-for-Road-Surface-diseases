from __future__ import annotations

import torch
import torch.nn.functional as F

from src.pipelines.train_module import CompositeGridLoss


def test_weighted_loss_backward_with_mask_and_soft_targets():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {
        "loss": {
            "ce_weight": 1.0,
            "focal_weight": 1.0,
            "soft_f1_weight": 0.2,
            "ordinal_weight": 0.1,
            "focal_gamma": 2.0,
            "class_weights": [0.35, 3.0, 2.3, 2.6],
            "focal_alpha": [0.35, 3.0, 2.3, 2.6],
        }
    }
    loss_fn = CompositeGridLoss(cfg, num_classes=4).to(device)
    logits = torch.randn(2, 4, 20, 35, device=device, requires_grad=True)
    target = torch.randint(0, 4, (2, 20, 35), device=device)
    mask = torch.ones(2, 20, 35, device=device)
    mask[:, :2, :2] = 0.0
    soft_target = F.one_hot(target, num_classes=4).permute(0, 3, 1, 2).float()

    if device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss, parts = loss_fn(logits, target, mask=mask, soft_target=soft_target)
    else:
        loss, parts = loss_fn(logits, target, mask=mask, soft_target=soft_target)
    loss.backward()

    assert torch.isfinite(loss).item()
    assert torch.isfinite(logits.grad).all().item()
    assert {"ce", "focal", "soft_f1", "ordinal", "total"} <= set(parts)
