from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import create_feature_backbone, ensure_nchw


class GridFPNClassificationModel(nn.Module):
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
        fpn_channels: int = 128,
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
            out_indices=(0, 1, 2, 3),
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            extra_kwargs=backbone_kwargs,
        )
        self.channels = channels
        self.lateral = nn.ModuleList([nn.Conv2d(ch, fpn_channels, kernel_size=1) for ch in channels])
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(fpn_channels),
                    nn.SiLU(inplace=True),
                )
                for _ in channels
            ]
        )
        self.head = nn.Sequential(
            nn.Conv2d(fpn_channels * len(channels), head_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(head_dropout),
            nn.Conv2d(head_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        feats = [ensure_nchw(feat, channels) for feat, channels in zip(features, self.channels)]
        laterals = [proj(feat) for proj, feat in zip(self.lateral, feats)]
        for idx in range(len(laterals) - 1, 0, -1):
            laterals[idx - 1] = laterals[idx - 1] + F.interpolate(
                laterals[idx],
                size=laterals[idx - 1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        smoothed = [smooth(feat) for smooth, feat in zip(self.smooth, laterals)]
        target_size = smoothed[0].shape[-2:]
        fused = torch.cat(
            [
                feat if feat.shape[-2:] == target_size else F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
                for feat in smoothed
            ],
            dim=1,
        )
        dense_logits = self.head(fused)
        return F.adaptive_avg_pool2d(dense_logits, output_size=(self.grid_rows, self.grid_cols))
