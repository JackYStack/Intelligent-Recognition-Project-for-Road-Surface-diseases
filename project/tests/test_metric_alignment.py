from __future__ import annotations

import numpy as np

from src.metrics.competition import macro_f1_accuracy
from src.utils.submission import flatten_grid, unflatten_grid


def test_fallback_metric_macro_f1_and_accuracy():
    y_true = np.array([[0, 0, 1, 1], [2, 2, 3, 3]])
    y_pred = np.array([[0, 1, 1, 1], [2, 0, 0, 3]])
    metrics = macro_f1_accuracy(y_true, y_pred, num_classes=4)
    # class f1: 0=0.4, 1=0.8, 2=2/3, 3=2/3
    expected = (0.4 + 0.8 + (2 / 3) + (2 / 3)) / 4
    assert abs(metrics["macro_f1"] - expected) < 1e-8
    assert metrics["accuracy"] == 5 / 8


def test_grid_flatten_matches_submission_order():
    grid = np.zeros((20, 35), dtype=np.int64)
    grid[0, 0] = 1
    grid[0, 34] = 2
    grid[1, 0] = 3
    grid[19, 34] = 1
    flat = flatten_grid(grid)
    assert flat[0] == 1
    assert flat[34] == 2
    assert flat[35] == 3
    assert flat[-1] == 1
    assert np.array_equal(unflatten_grid(flat), grid)

