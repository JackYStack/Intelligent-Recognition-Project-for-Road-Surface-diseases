from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import create_feature_backbone, ensure_nchw


class SegFormerPoolModel(nn.Module):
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
        decoder_channels: int = 192,
        decoder_dropout: float = 0.1,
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
        proj_channels = max(32, decoder_channels // len(channels))
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, proj_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(proj_channels),
                    nn.GELU(),
                )
                for ch in channels
            ]
        )
        fuse_channels = proj_channels * len(channels)
        self.decoder = nn.Sequential(
            nn.Conv2d(fuse_channels, decoder_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
            nn.Dropout2d(decoder_dropout),
            nn.Conv2d(decoder_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        target_size = None
        projected = []
        for feat, channels, proj in zip(features, self.channels, self.projections):
            feat = ensure_nchw(feat, channels)
            out = proj(feat)
            if target_size is None:
                target_size = out.shape[-2:]
            else:
                out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
            projected.append(out)
        dense_logits = self.decoder(torch.cat(projected, dim=1))
        return F.adaptive_avg_pool2d(dense_logits, output_size=(self.grid_rows, self.grid_cols))
