from __future__ import annotations

import numpy as np

from src.pipelines.pseudo import generate_pseudo_labels


def test_pseudo_thresholds_and_class1_vote_gate_are_class_specific():
    probs = np.full((1, 4, 1, 5), 0.001, dtype=np.float32)
    probs[0, 0, 0, 0] = 0.997
    probs[0, 1, 0, 1] = 0.60
    probs[0, 1, 0, 2] = 0.70
    probs[0, 2, 0, 3] = 0.91
    probs[0, 3, 0, 4] = 0.91
    probs = probs / probs.sum(axis=1, keepdims=True)

    vote_probs = []
    for idx in range(5):
        vote = probs.copy()
        if idx >= 3:
            vote[0, 1, 0, 1] = 0.01
            vote[0, 0, 0, 1] = 0.95
        if idx >= 2:
            vote[0, 1, 0, 2] = 0.01
            vote[0, 0, 0, 2] = 0.95
        vote_probs.append(vote)

    labels, mask, counts = generate_pseudo_labels(probs, vote_probs=vote_probs, class1_min_votes=3)
    assert labels.shape == (1, 1, 5)
    assert mask[0, 0].tolist() == [1.0, 1.0, 0.0, 1.0, 1.0]
    assert counts["selected_cells"] == 4
