from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from typing import Any

import numpy as np


def flatten_labels(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim == 4:
        arr = arr.argmax(axis=1)
    return arr.reshape(-1).astype(np.int64)


def macro_f1_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> dict[str, float]:
    true = flatten_labels(y_true)
    pred = flatten_labels(y_pred)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch after flatten: {true.shape} vs {pred.shape}")
    accuracy = float((true == pred).mean()) if true.size else 0.0
    f1s: list[float] = []
    for cls in range(num_classes):
        tp = float(np.sum((true == cls) & (pred == cls)))
        fp = float(np.sum((true != cls) & (pred == cls)))
        fn = float(np.sum((true == cls) & (pred != cls)))
        denom = (2.0 * tp + fp + fn)
        f1s.append(0.0 if denom == 0.0 else (2.0 * tp / denom))
    return {"macro_f1": float(np.mean(f1s)), "accuracy": accuracy}


def _load_backend(path: str | Path) -> Any:
    scorer_path = Path(path)
    if not scorer_path.exists():
        raise FileNotFoundError(scorer_path)
    spec = importlib.util.spec_from_file_location("competition_backend_scoring", scorer_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import scorer from {scorer_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_with_backend(
    pred_csv: str | Path,
    backend_scorer_path: str | Path,
    phase: str | None = None,
    ground_truth_csv: str | Path | None = None,
) -> dict[str, float]:
    module = _load_backend(backend_scorer_path)
    for name in ("score_submission", "evaluate_submission", "evaluate", "score"):
        fn = getattr(module, name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            kwargs: dict[str, Any] = {}
            for key, value in {
                "submission_path": pred_csv,
                "pred_csv": pred_csv,
                "prediction_path": pred_csv,
                "csv_path": pred_csv,
                "phase": phase,
                "ground_truth_path": ground_truth_csv,
                "gt_csv": ground_truth_csv,
            }.items():
                if value is not None and key in sig.parameters:
                    kwargs[key] = value
            result = fn(**kwargs) if kwargs else fn(pred_csv)
            if isinstance(result, dict):
                return {str(k): float(v) for k, v in result.items() if isinstance(v, (int, float))}
            if isinstance(result, tuple) and len(result) >= 2:
                return {"macro_f1": float(result[0]), "accuracy": float(result[1])}
            if isinstance(result, (int, float)):
                return {"macro_f1": float(result)}
    raise AttributeError("No supported scoring function found in backend/scoring.py")


def competition_score(
    y_true: np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
    pred_csv: str | Path | None = None,
    backend_scorer_path: str | Path | None = None,
    phase: str | None = None,
    ground_truth_csv: str | Path | None = None,
    num_classes: int = 4,
) -> dict[str, float]:
    if pred_csv is not None and backend_scorer_path:
        try:
            return score_with_backend(pred_csv, backend_scorer_path, phase=phase, ground_truth_csv=ground_truth_csv)
        except Exception as exc:
            print(f"Backend scorer unavailable, using fallback metrics: {exc}")
    if y_true is None or y_pred is None:
        raise ValueError("Fallback scoring requires y_true and y_pred")
    return macro_f1_accuracy(y_true, y_pred, num_classes=num_classes)

