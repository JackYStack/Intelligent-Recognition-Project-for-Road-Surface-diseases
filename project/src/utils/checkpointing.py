from __future__ import annotations

from pathlib import Path
from typing import Any


def checkpoint_state_dict(ckpt_path: str | Path) -> dict[str, Any]:
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise TypeError(f"Unsupported checkpoint object: {type(ckpt)!r}")


def strip_lightning_prefix(state_dict: dict[str, Any], prefix: str = "model.") -> dict[str, Any]:
    prefixed = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if prefixed:
        return prefixed
    return state_dict


def load_model_weights(model: Any, ckpt_path: str | Path, strict: bool = True) -> Any:
    state = strip_lightning_prefix(checkpoint_state_dict(ckpt_path))
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if missing or unexpected:
        print(f"Loaded with missing={missing[:10]} unexpected={unexpected[:10]}")
    return model
