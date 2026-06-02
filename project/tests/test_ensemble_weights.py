from __future__ import annotations

import numpy as np

from src.pipelines.ensemble import search_ensemble_weights


def test_oof_weight_search_prefers_better_model(tmp_path):
    targets = np.array([[[1, 0, 2, 3]]], dtype=np.int64)
    good = np.full((1, 4, 1, 4), 0.05, dtype=np.float32)
    weak = np.full((1, 4, 1, 4), 0.05, dtype=np.float32)
    for col, cls in enumerate(targets[0, 0]):
        good[0, cls, 0, col] = 0.85
        weak[0, 0, 0, col] = 0.85
    good /= good.sum(axis=1, keepdims=True)
    weak /= weak.sum(axis=1, keepdims=True)

    good_path = tmp_path / "good.npy"
    weak_path = tmp_path / "weak.npy"
    target_path = tmp_path / "target.npy"
    np.save(good_path, good)
    np.save(weak_path, weak)
    np.save(target_path, targets)

    weights, report = search_ensemble_weights([good_path, weak_path], [target_path], step=0.25)
    assert weights[0] > weights[1]
    assert report["macro_f1"] == 1.0
