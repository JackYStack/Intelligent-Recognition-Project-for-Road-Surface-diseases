from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Sequence

import numpy as np

from src.metrics.confusion import per_class_report
from src.utils.submission import image_names_from_dir, read_template, write_submission


def _as_list(paths: Sequence[str | Path]) -> list[Path]:
    return [Path(path) for path in paths]


def load_prob_arrays(paths: Sequence[str | Path]) -> np.ndarray:
    arrays = [np.load(path).astype(np.float32) for path in _as_list(paths)]
    if not arrays:
        raise ValueError("At least one probability file is required")
    for arr in arrays:
        if arr.ndim != 4:
            raise ValueError(f"Expected probability shape (N, C, H, W), got {arr.shape}")
    return np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]


def load_target_arrays(paths: Sequence[str | Path]) -> np.ndarray:
    arrays = [np.load(path).astype(np.int64) for path in _as_list(paths)]
    if not arrays:
        raise ValueError("At least one target file is required")
    for arr in arrays:
        if arr.ndim != 3:
            raise ValueError(f"Expected target shape (N, H, W), got {arr.shape}")
    return np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]


def apply_class_bias(probs: np.ndarray, bias: Sequence[float], eps: float = 1e-12, renormalize: bool = True) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float32)
    bias_arr = np.asarray(bias, dtype=np.float32).reshape(1, -1, 1, 1)
    if arr.ndim != 4:
        raise ValueError(f"Expected probs shape (N, C, H, W), got {arr.shape}")
    if arr.shape[1] != bias_arr.shape[1]:
        raise ValueError(f"Bias length {bias_arr.shape[1]} does not match class count {arr.shape[1]}")
    logits = np.log(np.clip(arr, eps, 1.0)) + bias_arr
    if not renormalize:
        return logits
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits).astype(np.float32)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), eps, None)


def predict_with_bias(probs: np.ndarray, bias: Sequence[float]) -> np.ndarray:
    scores = apply_class_bias(probs, bias, renormalize=False)
    return scores.argmax(axis=1).astype(np.int64)


def score_bias(probs: np.ndarray, targets: np.ndarray, bias: Sequence[float], num_classes: int = 4) -> dict:
    preds = predict_with_bias(probs, bias)
    return per_class_report(targets, preds, num_classes=num_classes)


def score_log_probs_bias(log_probs: np.ndarray, targets: np.ndarray, bias: Sequence[float], num_classes: int = 4) -> dict:
    bias_arr = np.asarray(bias, dtype=np.float32).reshape(1, -1, 1, 1)
    preds = (log_probs + bias_arr).argmax(axis=1).astype(np.int64)
    return per_class_report(targets, preds, num_classes=num_classes)


def search_class_bias(
    probs: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 4,
    passes: int = 3,
    coarse_min: float = -4.0,
    coarse_max: float = 4.0,
    coarse_step: float = 0.25,
    fine_radius: float = 0.5,
    fine_step: float = 0.05,
) -> tuple[np.ndarray, dict]:
    if probs.shape[0] != targets.shape[0] or probs.shape[2:] != targets.shape[1:]:
        raise ValueError(f"OOF probs/targets shape mismatch: {probs.shape} vs {targets.shape}")
    log_probs = np.log(np.clip(probs.astype(np.float32), 1e-12, 1.0))
    bias = np.zeros(num_classes, dtype=np.float32)
    best = score_log_probs_bias(log_probs, targets, bias, num_classes=num_classes)

    def scan(values: np.ndarray, current_bias: np.ndarray, best_report: dict) -> tuple[np.ndarray, dict]:
        updated = current_bias.copy()
        report = best_report
        for cls in range(1, num_classes):
            local_best = report
            local_bias = updated.copy()
            for value in values:
                trial = updated.copy()
                trial[cls] = float(value)
                trial_report = score_log_probs_bias(log_probs, targets, trial, num_classes=num_classes)
                if trial_report["macro_f1"] > local_best["macro_f1"]:
                    local_best = trial_report
                    local_bias = trial
            updated = local_bias
            report = local_best
        return updated, report

    coarse = np.arange(coarse_min, coarse_max + 0.5 * coarse_step, coarse_step, dtype=np.float32)
    for _ in range(max(1, passes)):
        bias, best = scan(coarse, bias, best)
    for _ in range(2):
        for cls in range(1, num_classes):
            values = np.arange(bias[cls] - fine_radius, bias[cls] + fine_radius + 0.5 * fine_step, fine_step, dtype=np.float32)
            local_best = best
            local_bias = bias.copy()
            for value in values:
                trial = bias.copy()
                trial[cls] = float(value)
                trial_report = score_log_probs_bias(log_probs, targets, trial, num_classes=num_classes)
                if trial_report["macro_f1"] > local_best["macro_f1"]:
                    local_best = trial_report
                    local_bias = trial
            bias = local_bias
            best = local_best
    return bias.astype(np.float32), best


def _phase_names(cfg: dict, probs_path: Path, count: int) -> list[str]:
    names_path = probs_path.with_suffix(".names.txt")
    if names_path.exists():
        names = names_path.read_text(encoding="utf-8").splitlines()
        if len(names) == count:
            return names
    data_cfg = cfg.get("data", {})
    template_path = data_cfg.get("template_path")
    if template_path and Path(template_path).exists():
        _, names = read_template(template_path)
        if len(names) == count:
            return names
    return image_names_from_dir(data_cfg["test_image_dir"])


def run_calibrate(
    cfg: dict,
    oof_probs: Sequence[str | Path],
    oof_targets: Sequence[str | Path],
    phase_probs: str | Path | None = None,
    out_dir: str | Path = "outputs/calibration",
    out_csv: str | Path | None = None,
    out_probs: str | Path | None = None,
) -> dict:
    num_classes = int(cfg.get("data", {}).get("num_classes", 4))
    probs = load_prob_arrays(oof_probs)
    targets = load_target_arrays(oof_targets)
    before = score_bias(probs, targets, np.zeros(num_classes, dtype=np.float32), num_classes=num_classes)
    bias, after = search_class_bias(probs, targets, num_classes=num_classes)

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "bias": bias.tolist(),
        "before": before,
        "after": after,
        "oof_probs": [str(path) for path in oof_probs],
        "oof_targets": [str(path) for path in oof_targets],
    }
    (output_dir / "calibration.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    if phase_probs is not None:
        phase_path = Path(phase_probs)
        phase = np.load(phase_path).astype(np.float32)
        calibrated = apply_class_bias(phase, bias, renormalize=True)
        probs_out = Path(out_probs or output_dir / "probs_calibrated.npy")
        probs_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(probs_out, calibrated)
        names = _phase_names(cfg, phase_path, calibrated.shape[0])
        template_path = cfg.get("data", {}).get("template_path")
        csv_path = Path(out_csv or output_dir / "submission_calibrated.csv")
        write_submission(names, calibrated.argmax(axis=1), csv_path, template_path=template_path, strict_template=bool(template_path))
        result["phase_probs"] = str(phase_path)
        result["calibrated_probs"] = str(probs_out)
        result["submission"] = str(csv_path)
        (output_dir / "calibration.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return deepcopy(result)
