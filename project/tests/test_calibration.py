from __future__ import annotations

import numpy as np

from src.pipelines.calibrate import apply_class_bias, search_class_bias


def test_class_bias_preserves_shape_and_probability_sum():
    probs = np.full((2, 4, 20, 35), 0.25, dtype=np.float32)
    calibrated = apply_class_bias(probs, [0.0, 1.0, -0.5, 0.25], renormalize=True)
    assert calibrated.shape == probs.shape
    assert np.allclose(calibrated.sum(axis=1), 1.0, atol=1e-6)


def test_search_class_bias_does_not_degrade_macro_f1():
    probs = np.zeros((1, 4, 1, 4), dtype=np.float32)
    probs[:, :, :, :] = 0.05
    probs[0, 0, 0, 0] = 0.45
    probs[0, 1, 0, 0] = 0.40
    probs[0, 0, 0, 1] = 0.42
    probs[0, 1, 0, 1] = 0.41
    probs[0, 2, 0, 2] = 0.80
    probs[0, 3, 0, 3] = 0.80
    probs = probs / probs.sum(axis=1, keepdims=True)
    targets = np.array([[[1, 1, 2, 3]]], dtype=np.int64)

    bias, report = search_class_bias(probs, targets, num_classes=4, coarse_step=0.5, fine_step=0.1)
    assert bias.shape == (4,)
    assert report["macro_f1"] >= 0.5
    assert bias[1] > 0
