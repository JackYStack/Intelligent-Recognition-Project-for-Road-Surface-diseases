from __future__ import annotations

from src.models.grid_fpn_head import GridFPNClassificationModel
from src.models.grid_head import GridClassificationModel
from src.models.seg_pool_head import SegFormerPoolModel


def build_model(cfg: dict):
    model_cfg = cfg.get("model", cfg)
    data_cfg = cfg.get("data", {})
    model_type = str(model_cfg.get("type", "grid")).lower()
    common = {
        "backbone_name": model_cfg["backbone_name"],
        "num_classes": int(data_cfg.get("num_classes", model_cfg.get("num_classes", 4))),
        "grid_rows": int(data_cfg.get("grid_rows", model_cfg.get("grid_rows", 20))),
        "grid_cols": int(data_cfg.get("grid_cols", model_cfg.get("grid_cols", 35))),
        "pretrained": bool(model_cfg.get("pretrained", True)),
        "in_chans": int(model_cfg.get("in_chans", 3)),
        "drop_rate": float(model_cfg.get("drop_rate", 0.0)),
        "drop_path_rate": float(model_cfg.get("drop_path_rate", 0.0)),
        "backbone_kwargs": dict(model_cfg.get("backbone_kwargs", {})),
    }
    if model_type in {"grid", "convnextv2", "swin"}:
        return GridClassificationModel(
            **common,
            head_channels=int(model_cfg.get("head_channels", 256)),
            head_dropout=float(model_cfg.get("head_dropout", 0.1)),
        )
    if model_type in {"grid_fpn", "fpn"}:
        return GridFPNClassificationModel(
            **common,
            fpn_channels=int(model_cfg.get("fpn_channels", 128)),
            head_channels=int(model_cfg.get("head_channels", 256)),
            head_dropout=float(model_cfg.get("head_dropout", 0.1)),
        )
    if model_type in {"segformer", "seg_pool", "segmentation"}:
        return SegFormerPoolModel(
            **common,
            decoder_channels=int(model_cfg.get("decoder_channels", 192)),
            decoder_dropout=float(model_cfg.get("decoder_dropout", 0.1)),
        )
    raise ValueError(f"Unsupported model.type: {model_type}")
