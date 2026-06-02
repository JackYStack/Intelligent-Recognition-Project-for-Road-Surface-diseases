from __future__ import annotations

from typing import Any, Sequence

import torch


def require_timm():
    try:
        import timm
    except Exception as exc:
        raise ImportError("timm is required for model creation. Install requirements.txt first.") from exc
    return timm


def assert_timm_model_exists(model_name: str) -> None:
    timm = require_timm()
    try:
        if model_name not in timm.list_models(model_name):
            matches = timm.list_models(f"*{model_name}*")[:10]
            hint = f" Similar matches: {matches}" if matches else ""
            raise ValueError(f"Unknown timm model: {model_name}.{hint}")
    except ValueError:
        raise
    except Exception:
        # Some local timm builds do not list tagged hub aliases reliably.
        return


def create_feature_backbone(
    model_name: str,
    pretrained: bool = True,
    in_chans: int = 3,
    out_indices: Sequence[int] | None = None,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
    extra_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, list[int]]:
    timm = require_timm()
    kwargs = {
        "features_only": True,
        "pretrained": pretrained,
        "in_chans": in_chans,
        "drop_rate": drop_rate,
        "drop_path_rate": drop_path_rate,
    }
    if out_indices is not None:
        kwargs["out_indices"] = tuple(out_indices)
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    try:
        model = timm.create_model(model_name, **kwargs)
    except Exception as exc:
        matches = []
        try:
            matches = timm.list_models(f"*{model_name.split('.')[0]}*")[:10]
        except Exception:
            pass
        raise RuntimeError(f"Failed to create timm backbone {model_name!r}. Matches={matches}") from exc
    channels = list(model.feature_info.channels())
    return model, channels


def ensure_nchw(feature: torch.Tensor, channels_hint: int | None = None) -> torch.Tensor:
    if feature.ndim != 4:
        raise ValueError(f"Expected 4D feature map, got {feature.shape}")
    if channels_hint is not None and feature.shape[1] != channels_hint and feature.shape[-1] == channels_hint:
        return feature.permute(0, 3, 1, 2).contiguous()
    if feature.shape[1] > feature.shape[-1] and feature.shape[-1] <= 2048:
        return feature
    return feature
