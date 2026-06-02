from __future__ import annotations

from pathlib import Path

import torch

from src.models.factory import build_model
from src.utils.checkpointing import load_model_weights


def export_onnx(cfg: dict, ckpt_path: str | Path, out_path: str | Path, opset: int = 17) -> Path:
    data_cfg = cfg.get("data", {})
    model = build_model(cfg)
    load_model_weights(model, ckpt_path, strict=False)
    model.eval()
    height = int(data_cfg.get("image_height", 640))
    width = int(data_cfg.get("image_width", 1120))
    dummy = torch.randn(1, 3, height, width)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(output),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    return output
