from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np

from src.data.dataset import GridSample, find_label_path, scan_image_samples
from src.data.parsers import NUM_CLASSES, parse_label


def class_counts_for_label(label_path: str | Path, num_classes: int = NUM_CLASSES) -> np.ndarray:
    grid = parse_label(label_path)
    return np.bincount(grid.reshape(-1), minlength=num_classes).astype(np.float64)


def make_multilabel_folds(
    image_dir: str | Path,
    label_dir: str | Path,
    n_splits: int = 5,
    seed: int = 20260410,
) -> list[dict]:
    samples = scan_image_samples(image_dir, label_dir=label_dir, require_labels=True)
    rows: list[dict] = []
    for sample in samples:
        counts = class_counts_for_label(sample.label_path)
        rows.append(
            {
                "image_name": sample.image_name,
                "image_path": str(sample.image_path),
                "label_path": str(sample.label_path),
                "counts": counts,
                "positive": float(counts[1:].sum()),
            }
        )

    rng = np.random.default_rng(seed)
    order = np.arange(len(rows))
    rng.shuffle(order)
    order = sorted(order.tolist(), key=lambda idx: (-rows[idx]["positive"], rows[idx]["image_name"]))

    total = np.sum([row["counts"] for row in rows], axis=0)
    target = total / float(n_splits)
    fold_counts = np.zeros((n_splits, NUM_CLASSES), dtype=np.float64)
    fold_sizes = np.zeros(n_splits, dtype=np.float64)
    assignments = np.full(len(rows), -1, dtype=np.int64)

    for idx in order:
        counts = rows[idx]["counts"]
        scores = []
        for fold in range(n_splits):
            new_counts = fold_counts[fold] + counts
            balance = np.square((new_counts - target) / np.maximum(target, 1.0)).sum()
            size_penalty = 0.02 * (fold_sizes[fold] + 1.0)
            scores.append(balance + size_penalty)
        chosen = int(np.argmin(scores))
        assignments[idx] = chosen
        fold_counts[chosen] += counts
        fold_sizes[chosen] += 1

    output: list[dict] = []
    for row, fold in zip(rows, assignments):
        item = {k: v for k, v in row.items() if k != "counts"}
        item["fold"] = int(fold)
        for cls in range(NUM_CLASSES):
            item[f"class_{cls}_count"] = int(row["counts"][cls])
        output.append(item)
    return sorted(output, key=lambda x: x["image_name"])


def save_folds_csv(rows: Sequence[dict], out_csv: str | Path) -> Path:
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_name",
        "image_path",
        "label_path",
        "fold",
        "class_0_count",
        "class_1_count",
        "class_2_count",
        "class_3_count",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return path


def load_folds_csv(path: str | Path) -> list[GridSample]:
    samples: list[GridSample] = []
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples.append(
                GridSample(
                    image_path=Path(row["image_path"]),
                    label_path=Path(row["label_path"]) if row.get("label_path") else None,
                    image_name=row["image_name"],
                    fold=int(row["fold"]),
                )
            )
    return samples


def ensure_folds(data_cfg: dict, seed: int = 20260410) -> list[GridSample]:
    folds_path = Path(data_cfg.get("folds_path", "outputs/folds.csv"))
    if folds_path.exists():
        return load_folds_csv(folds_path)
    root = Path(data_cfg["root"])
    image_dir = root / data_cfg.get("image_dir", "images")
    label_dir = root / data_cfg.get("label_dir", "labels")
    rows = make_multilabel_folds(
        image_dir=image_dir,
        label_dir=label_dir,
        n_splits=int(data_cfg.get("fold_count", 5)),
        seed=seed,
    )
    save_folds_csv(rows, folds_path)
    return load_folds_csv(folds_path)


def split_samples(samples: Sequence[GridSample], fold: int | None) -> tuple[list[GridSample], list[GridSample]]:
    if fold is None:
        return list(samples), list(samples)
    train_samples = [sample for sample in samples if sample.fold != fold]
    val_samples = [sample for sample in samples if sample.fold == fold]
    return train_samples, val_samples

