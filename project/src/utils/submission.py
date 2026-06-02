from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

DEFAULT_GRID_ROWS = 20
DEFAULT_GRID_COLS = 35
DEFAULT_NUM_CLASSES = 4


def grid_columns(rows: int = DEFAULT_GRID_ROWS, cols: int = DEFAULT_GRID_COLS) -> list[str]:
    return [f"row_{r}_col_{c}" for r in range(1, rows + 1) for c in range(1, cols + 1)]


def submission_columns(rows: int = DEFAULT_GRID_ROWS, cols: int = DEFAULT_GRID_COLS) -> list[str]:
    return ["image_name", *grid_columns(rows, cols)]


def flatten_grid(grid: np.ndarray, rows: int = DEFAULT_GRID_ROWS, cols: int = DEFAULT_GRID_COLS) -> np.ndarray:
    arr = np.asarray(grid)
    if arr.shape == (rows, cols):
        return arr.reshape(rows * cols)
    if arr.shape == (rows * cols,):
        return arr
    raise ValueError(f"Expected grid shape {(rows, cols)} or {(rows * cols,)}, got {arr.shape}")


def unflatten_grid(values: Sequence[int], rows: int = DEFAULT_GRID_ROWS, cols: int = DEFAULT_GRID_COLS) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.size != rows * cols:
        raise ValueError(f"Expected {rows * cols} values, got {arr.size}")
    return arr.reshape(rows, cols)


def validate_label_values(values: np.ndarray, num_classes: int = DEFAULT_NUM_CLASSES) -> None:
    arr = np.asarray(values)
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.equal(arr, np.round(arr))):
            raise ValueError("Submission labels must be integers")
        arr = arr.astype(np.int64)
    bad = arr[(arr < 0) | (arr >= num_classes)]
    if bad.size:
        uniq = sorted(set(int(x) for x in bad.reshape(-1)))
        raise ValueError(f"Labels must be in [0, {num_classes - 1}], found {uniq[:10]}")


def read_template(template_path: str | Path) -> tuple[list[str], list[str]]:
    path = Path(template_path)
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        image_names = [row[0] for row in reader if row]
    return header, image_names


def image_names_from_dir(image_dir: str | Path) -> list[str]:
    path = Path(image_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    return sorted(p.name for p in path.iterdir() if p.suffix.lower() in exts)


def write_submission(
    image_names: Sequence[str],
    predictions: np.ndarray,
    out_csv: str | Path,
    template_path: str | Path | None = None,
    rows: int = DEFAULT_GRID_ROWS,
    cols: int = DEFAULT_GRID_COLS,
    num_classes: int = DEFAULT_NUM_CLASSES,
    strict_template: bool = True,
) -> Path:
    names = list(image_names)
    preds = np.asarray(predictions)
    if preds.ndim == 3:
        if preds.shape[1:] != (rows, cols):
            raise ValueError(f"Expected prediction shape (N, {rows}, {cols}), got {preds.shape}")
        flat = preds.reshape(preds.shape[0], rows * cols)
    elif preds.ndim == 2:
        if preds.shape[1] != rows * cols:
            raise ValueError(f"Expected prediction shape (N, {rows * cols}), got {preds.shape}")
        flat = preds
    else:
        raise ValueError(f"Expected 2D or 3D predictions, got shape {preds.shape}")
    if len(names) != flat.shape[0]:
        raise ValueError(f"Got {len(names)} image names for {flat.shape[0]} prediction rows")
    validate_label_values(flat, num_classes=num_classes)

    expected_header = submission_columns(rows, cols)
    output_names = names
    pred_by_name = {name: flat[i].astype(np.int64) for i, name in enumerate(names)}
    if template_path is not None:
        header, template_names = read_template(template_path)
        if header != expected_header:
            raise ValueError("Template header does not match the required row-major 20x35 format")
        if strict_template and set(template_names) != set(names):
            missing = sorted(set(template_names) - set(names))[:5]
            extra = sorted(set(names) - set(template_names))[:5]
            raise ValueError(f"Image names do not match template. Missing={missing}, extra={extra}")
        output_names = [name for name in template_names if name in pred_by_name]

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(expected_header)
        for name in output_names:
            writer.writerow([name, *pred_by_name[name].tolist()])
    return out_path


def validate_submission_csv(
    csv_path: str | Path,
    template_path: str | Path | None = None,
    rows: int = DEFAULT_GRID_ROWS,
    cols: int = DEFAULT_GRID_COLS,
    num_classes: int = DEFAULT_NUM_CLASSES,
) -> None:
    expected_header = submission_columns(rows, cols)
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != expected_header:
            raise ValueError("Submission columns are not aligned to the official template")
        image_names: list[str] = []
        values: list[list[int]] = []
        for row in reader:
            if len(row) != 1 + rows * cols:
                raise ValueError(f"Row {len(image_names) + 2} has {len(row)} columns")
            image_names.append(row[0])
            values.append([int(x) for x in row[1:]])
    validate_label_values(np.asarray(values), num_classes=num_classes)
    if template_path is not None:
        template_header, template_names = read_template(template_path)
        if template_header != expected_header:
            raise ValueError("Template header is invalid")
        if image_names != template_names:
            raise ValueError("Submission image order does not match template")

