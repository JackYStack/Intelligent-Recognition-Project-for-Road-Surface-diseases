from __future__ import annotations

import torch
import pytest

from src.models.grid_fpn_head import GridFPNClassificationModel


def test_grid_fpn_outputs_official_grid_shape():
    pytest.importorskip("timm")
    model = GridFPNClassificationModel(
        backbone_name="resnet18",
        num_classes=4,
        grid_rows=20,
        grid_cols=35,
        pretrained=False,
        fpn_channels=16,
        head_channels=32,
    )
    model.eval()
    with torch.inference_mode():
        out = model(torch.randn(2, 3, 96, 168))
    assert tuple(out.shape) == (2, 4, 20, 35)
