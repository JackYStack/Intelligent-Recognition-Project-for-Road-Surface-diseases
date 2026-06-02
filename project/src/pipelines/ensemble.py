from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.metrics.confusion import per_class_report
from src.utils.submission import image_names_from_dir, read_template, write_submission


def load_probs(path: str | Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 4:
        raise ValueError(f"Expected probs shape (N, C, 20, 35), got {arr.shape} from {path}")
    return arr.astype(np.float32)


def _split_group(group: str | Path | Sequence[str | Path]) -> list[str | Path]:
    if isinstance(group, (str, Path)):
        text = str(group)
        return [item for item in text.split(",") if item]
    return list(group)


def load_prob_group(group: str | Path | Sequence[str | Path]) -> np.ndarray:
    paths = _split_group(group)
    arrays = [load_probs(path) for path in paths]
    if not arrays:
        raise ValueError("OOF probability group is empty")
    return np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]


def load_targets(paths: Sequence[str | Path]) -> np.ndarray:
    arrays = [np.load(path).astype(np.int64) for path in paths]
    if not arrays:
        raise ValueError("OOF target files are required for weight search")
    for arr in arrays:
        if arr.ndim != 3:
            raise ValueError(f"Expected targets shape (N, 20, 35), got {arr.shape}")
    return np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]


def simplex_weights(num_models: int, step: float = 0.05) -> list[np.ndarray]:
    if num_models < 1:
        raise ValueError("num_models must be positive")
    if step <= 0 or step > 1:
        raise ValueError("step must be in (0, 1]")
    ticks = max(1, int(round(1.0 / step)))
    results: list[np.ndarray] = []

    def rec(prefix: list[int], remaining: int, slots: int) -> None:
        if slots == 1:
            results.append(np.asarray(prefix + [remaining], dtype=np.float32) / float(ticks))
            return
        for value in range(remaining + 1):
            rec(prefix + [value], remaining - value, slots - 1)

    rec([], ticks, num_models)
    return results


def search_ensemble_weights(
    oof_groups: Sequence[str | Path | Sequence[str | Path]],
    oof_targets: Sequence[str | Path],
    step: float = 0.05,
    num_classes: int = 4,
) -> tuple[np.ndarray, dict]:
    arrays = [load_prob_group(group) for group in oof_groups]
    targets = load_targets(oof_targets)
    if not arrays:
        raise ValueError("At least one OOF probability group is required")
    base_shape = arrays[0].shape
    for arr in arrays[1:]:
        if arr.shape != base_shape:
            raise ValueError(f"OOF ensemble shapes differ: {base_shape} vs {arr.shape}")
    if targets.shape[0] != base_shape[0] or targets.shape[1:] != base_shape[2:]:
        raise ValueError(f"OOF targets shape {targets.shape} does not align with probabilities {base_shape}")

    best_weights = np.ones(len(arrays), dtype=np.float32) / float(len(arrays))
    best_report = per_class_report(targets, np.average(np.stack(arrays, axis=0), axis=0).argmax(axis=1), num_classes=num_classes)
    stacked = np.stack(arrays, axis=0)
    for weights in simplex_weights(len(arrays), step=step):
        probs = np.tensordot(weights, stacked, axes=(0, 0))
        report = per_class_report(targets, probs.argmax(axis=1), num_classes=num_classes)
        if report["macro_f1"] > best_report["macro_f1"]:
            best_weights = weights.astype(np.float32)
            best_report = report
    return best_weights, best_report


def run_ensemble(
    cfg: dict,
    inputs: list[str | Path],
    weights: list[float] | None = None,
    out_csv: str | Path = "outputs/ensemble/submission.csv",
    out_probs: str | Path | None = None,
    oof_input_groups: Sequence[str | Path | Sequence[str | Path]] | None = None,
    oof_targets: Sequence[str | Path] | None = None,
    weight_step: float = 0.05,
) -> Path:
    arrays = [load_probs(path) for path in inputs]
    base_shape = arrays[0].shape
    for arr in arrays[1:]:
        if arr.shape != base_shape:
            raise ValueError(f"Ensemble shapes differ: {base_shape} vs {arr.shape}")
    weight_report = None
    if weights is None and oof_input_groups and oof_targets:
        weights_arr, weight_report = search_ensemble_weights(
            oof_input_groups,
            oof_targets,
            step=weight_step,
            num_classes=int(cfg.get("data", {}).get("num_classes", 4)),
        )
    elif weights is None:
        weights_arr = np.ones(len(arrays), dtype=np.float32) / len(arrays)
    else:
        weights_arr = np.asarray(weights, dtype=np.float32)
        weights_arr = weights_arr / weights_arr.sum()
    if len(weights_arr) != len(arrays):
        raise ValueError(f"Got {len(weights_arr)} weights for {len(arrays)} inputs")
    probs = np.zeros_like(arrays[0], dtype=np.float32)
    for weight, arr in zip(weights_arr, arrays):
        probs += weight * arr
    if out_probs is not None:
        Path(out_probs).parent.mkdir(parents=True, exist_ok=True)
        np.save(out_probs, probs)
    weights_path = Path(out_csv).with_suffix(".weights.json")
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_payload = {"inputs": [str(path) for path in inputs], "weights": weights_arr.astype(float).tolist()}
    if weight_report is not None:
        weights_payload["oof_report"] = weight_report
    weights_path.write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")

    data_cfg = cfg.get("data", {})
    template_path = data_cfg.get("template_path")
    if template_path and Path(template_path).exists():
        _, names = read_template(template_path)
    else:
        names = image_names_from_dir(data_cfg["test_image_dir"])
    if len(names) != probs.shape[0]:
        raise ValueError(f"Got {probs.shape[0]} prediction rows but {len(names)} image names")
    preds = probs.argmax(axis=1)
    return write_submission(names, preds, out_csv, template_path=template_path, strict_template=bool(template_path))
