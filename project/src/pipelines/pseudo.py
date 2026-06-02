from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.utils.submission import image_names_from_dir, read_template


DEFAULT_THRESHOLDS = {"class0": 0.995, "class1": 0.55, "class2": 0.90, "class3": 0.90}


def _names_for_probs(cfg: dict, probs_path: Path, count: int) -> list[str]:
    names_path = probs_path.with_suffix(".names.txt")
    if names_path.exists():
        names = names_path.read_text(encoding="utf-8").splitlines()
        if len(names) == count:
            return names
    template_path = cfg.get("data", {}).get("template_path")
    if template_path and Path(template_path).exists():
        _, names = read_template(template_path)
        if len(names) == count:
            return names
    return image_names_from_dir(cfg["data"]["test_image_dir"])


def generate_pseudo_labels(
    probs: np.ndarray,
    vote_probs: Sequence[np.ndarray] | None = None,
    thresholds: dict | None = None,
    class1_min_votes: int = 3,
) -> tuple[np.ndarray, np.ndarray, dict]:
    arr = np.asarray(probs, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected probs shape (N, C, H, W), got {arr.shape}")
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    labels = arr.argmax(axis=1).astype(np.int64)
    confidence = arr.max(axis=1)
    mask = np.zeros_like(labels, dtype=np.float32)
    for cls in range(arr.shape[1]):
        key = f"class{cls}"
        cls_mask = (labels == cls) & (confidence >= float(thresholds.get(key, 1.0)))
        if cls == 1 and vote_probs:
            votes = np.zeros_like(labels, dtype=np.int16)
            for vote in vote_probs:
                vote_arr = np.asarray(vote)
                if vote_arr.shape != arr.shape:
                    raise ValueError(f"Vote probs shape {vote_arr.shape} differs from {arr.shape}")
                votes += (vote_arr.argmax(axis=1) == 1).astype(np.int16)
            cls_mask = cls_mask & (votes >= int(class1_min_votes))
        mask[cls_mask] = 1.0
    counts = {
        "selected_cells": int(mask.sum()),
        "total_cells": int(mask.size),
        "selected_ratio": float(mask.mean()),
        "label_counts": np.bincount(labels.reshape(-1), minlength=arr.shape[1]).astype(int).tolist(),
        "selected_counts": [int(((labels == cls) & (mask > 0)).sum()) for cls in range(arr.shape[1])],
    }
    return labels, mask, counts


def run_pseudo(
    cfg: dict,
    probs_path: str | Path,
    vote_probs: Sequence[str | Path] | None = None,
    out_dir: str | Path = "outputs/pseudo",
) -> dict:
    pseudo_cfg = cfg.get("pseudo", {})
    probs_file = Path(probs_path)
    probs = np.load(probs_file).astype(np.float32)
    votes = [np.load(path).astype(np.float32) for path in (vote_probs or [])]
    labels, mask, counts = generate_pseudo_labels(
        probs,
        vote_probs=votes,
        thresholds=pseudo_cfg.get("thresholds"),
        class1_min_votes=int(pseudo_cfg.get("class1_min_votes", 3)),
    )

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / "pseudo_labels.npy"
    mask_path = output_dir / "pseudo_mask.npy"
    probs_out = output_dir / "pseudo_probs.npy"
    names_path = output_dir / "pseudo.names.txt"
    np.save(labels_path, labels)
    np.save(mask_path, mask)
    np.save(probs_out, probs)
    names = _names_for_probs(cfg, probs_file, probs.shape[0])
    names_path.write_text("\n".join(names), encoding="utf-8")

    result = {
        **counts,
        "labels_path": str(labels_path),
        "mask_path": str(mask_path),
        "probs_path": str(probs_out),
        "names_path": str(names_path),
        "thresholds": {**DEFAULT_THRESHOLDS, **(pseudo_cfg.get("thresholds") or {})},
        "class1_min_votes": int(pseudo_cfg.get("class1_min_votes", 3)),
    }
    (output_dir / "pseudo_meta.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
