from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> np.ndarray:
    true = np.asarray(y_true).reshape(-1).astype(np.int64)
    pred = np.asarray(y_pred).reshape(-1).astype(np.int64)
    valid = (true >= 0) & (true < num_classes) & (pred >= 0) & (pred < num_classes)
    encoded = true[valid] * num_classes + pred[valid]
    return np.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes).astype(np.int64)


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> np.ndarray:
    mat = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    denom = mat.sum(axis=1).clip(min=1)
    return np.diag(mat) / denom


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> dict:
    mat = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    rows = []
    f1s = []
    for cls in range(num_classes):
        tp = float(mat[cls, cls])
        fp = float(mat[:, cls].sum() - mat[cls, cls])
        fn = float(mat[cls, :].sum() - mat[cls, cls])
        precision = 0.0 if tp + fp == 0.0 else tp / (tp + fp)
        recall = 0.0 if tp + fn == 0.0 else tp / (tp + fn)
        f1 = 0.0 if 2.0 * tp + fp + fn == 0.0 else 2.0 * tp / (2.0 * tp + fp + fn)
        f1s.append(f1)
        rows.append(
            {
                "class": cls,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(mat[cls, :].sum()),
                "pred_count": int(mat[:, cls].sum()),
            }
        )
    flat_true = np.asarray(y_true).reshape(-1)
    flat_pred = np.asarray(y_pred).reshape(-1)
    return {
        "macro_f1": float(np.mean(f1s)),
        "accuracy": float((flat_true == flat_pred).mean()) if flat_true.size else 0.0,
        "per_class": rows,
        "confusion_matrix": mat.tolist(),
        "true_counts": mat.sum(axis=1).astype(int).tolist(),
        "pred_counts": mat.sum(axis=0).astype(int).tolist(),
    }
