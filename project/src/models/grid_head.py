from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import create_feature_backbone, ensure_nchw


class GridClassificationModel(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 4,
        grid_rows: int = 20,
        grid_cols: int = 35,
        pretrained: bool = True,
        in_chans: int = 3,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        head_channels: int = 256,
        head_dropout: float = 0.1,
        backbone_kwargs: dict | None = None,
    ) -> None:
        super().__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.backbone, channels = create_feature_backbone(
            model_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            out_indices=None,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            extra_kwargs=backbone_kwargs,
        )
        in_channels = channels[-1]
        self.in_channels = in_channels
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(head_dropout),
            nn.Conv2d(head_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        feat = features[-1] if isinstance(features, (list, tuple)) else features
        feat = ensure_nchw(feat, self.in_channels)
        logits = self.head(feat)
        return F.interpolate(logits, size=(self.grid_rows, self.grid_cols), mode="bilinear", align_corners=False)
