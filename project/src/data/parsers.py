from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.utils.submission import grid_columns, validate_label_values

GRID_ROWS = 20
GRID_COLS = 35
NUM_CLASSES = 4
TXT_CLASS_FIELDS = {
    "Bad_Crack": 1,
    "Bad_Repair": 2,
    "Markline": 3,
}
SUPPORTED_LABEL_SUFFIXES = (".txt", ".csv", ".json", ".npy")


class LabelParserError(ValueError):
    pass


def _validate_grid(grid: np.ndarray, rows: int = GRID_ROWS, cols: int = GRID_COLS) -> np.ndarray:
    arr = np.asarray(grid)
    if arr.shape == (rows * cols,):
        arr = arr.reshape(rows, cols)
    if arr.shape != (rows, cols):
        raise LabelParserError(f"Expected label grid shape {(rows, cols)}, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.equal(arr, np.round(arr))):
            raise LabelParserError("Label grid contains non-integer values")
        arr = arr.astype(np.int64)
    arr = arr.astype(np.int64, copy=False)
    try:
        validate_label_values(arr, num_classes=NUM_CLASSES)
    except ValueError as exc:
        raise LabelParserError(str(exc)) from exc
    return arr


def parse_txt_label(path: str | Path, rows: int = GRID_ROWS, cols: int = GRID_COLS) -> np.ndarray:
    label_path = Path(path)
    grid = np.zeros((rows, cols), dtype=np.int64)
    declared_counts: dict[str, int] = {}
    actual_counts = {name: 0 for name in TXT_CLASS_FIELDS}
    count_re = re.compile(r"^(Bad_Crack|Bad_Repair|Markline)BlockCount:(\d+)$")
    pos_re = re.compile(r"^(Bad_Crack|Bad_Repair|Markline)BlockPos:(\d+),(\d+)$")

    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        count_match = count_re.match(line)
        if count_match:
            declared_counts[count_match.group(1)] = int(count_match.group(2))
            continue
        pos_match = pos_re.match(line)
        if not pos_match:
            continue
        name, x_raw, y_raw = pos_match.groups()
        x = int(x_raw)
        y = int(y_raw)
        if not (1 <= x <= cols and 1 <= y <= rows):
            raise LabelParserError(f"{label_path}:{line_no} coordinate out of range: x={x}, y={y}")
        row = y - 1
        col = x - 1
        cls = TXT_CLASS_FIELDS[name]
        if grid[row, col] not in (0, cls):
            raise LabelParserError(
                f"{label_path}:{line_no} overlapping labels at row={y}, col={x}: "
                f"{grid[row, col]} and {cls}"
            )
        grid[row, col] = cls
        actual_counts[name] += 1

    for name, expected in declared_counts.items():
        actual = actual_counts[name]
        if expected != actual:
            raise LabelParserError(f"{label_path} count mismatch for {name}: declared {expected}, parsed {actual}")
    return _validate_grid(grid, rows=rows, cols=cols)


def _grid_from_mapping(data: dict[str, Any], rows: int, cols: int) -> np.ndarray:
    for key in ("grid", "labels", "mask", "target"):
        if key in data:
            return _validate_grid(np.asarray(data[key]), rows=rows, cols=cols)
    columns = grid_columns(rows, cols)
    if all(col in data for col in columns):
        return _validate_grid(np.asarray([data[col] for col in columns]), rows=rows, cols=cols)
    if "cells" in data and isinstance(data["cells"], list):
        grid = np.zeros((rows, cols), dtype=np.int64)
        for item in data["cells"]:
            row = int(item.get("row", item.get("y")))
            col = int(item.get("col", item.get("x")))
            label = int(item.get("label", item.get("class", item.get("value"))))
            if not (1 <= row <= rows and 1 <= col <= cols):
                raise LabelParserError(f"JSON sparse cell out of range: row={row}, col={col}")
            grid[row - 1, col - 1] = label
        return _validate_grid(grid, rows=rows, cols=cols)
    raise LabelParserError("JSON label must contain grid/labels/mask/target, row_col keys, or sparse cells")


def parse_json_label(path: str | Path, rows: int = GRID_ROWS, cols: int = GRID_COLS) -> np.ndarray:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return _grid_from_mapping(data, rows=rows, cols=cols)
    return _validate_grid(np.asarray(data), rows=rows, cols=cols)


def parse_npy_label(path: str | Path, rows: int = GRID_ROWS, cols: int = GRID_COLS) -> np.ndarray:
    arr = np.load(Path(path), allow_pickle=False)
    if arr.ndim == 3 and arr.shape[0] == NUM_CLASSES:
        arr = arr.argmax(axis=0)
    return _validate_grid(arr, rows=rows, cols=cols)


def parse_csv_label(path: str | Path, rows: int = GRID_ROWS, cols: int = GRID_COLS) -> np.ndarray:
    import pandas as pd

    df = pd.read_csv(path)
    columns = grid_columns(rows, cols)
    if all(col in df.columns for col in columns):
        return _validate_grid(df.iloc[0][columns].to_numpy(), rows=rows, cols=cols)
    lower = {str(c).lower(): c for c in df.columns}
    if {"row", "col", "label"}.issubset(lower):
        grid = np.zeros((rows, cols), dtype=np.int64)
        for _, item in df.iterrows():
            row = int(item[lower["row"]])
            col = int(item[lower["col"]])
            label = int(item[lower["label"]])
            if not (1 <= row <= rows and 1 <= col <= cols):
                raise LabelParserError(f"CSV sparse cell out of range: row={row}, col={col}")
            grid[row - 1, col - 1] = label
        return _validate_grid(grid, rows=rows, cols=cols)
    if {"x", "y", "label"}.issubset(lower):
        grid = np.zeros((rows, cols), dtype=np.int64)
        for _, item in df.iterrows():
            col = int(item[lower["x"]])
            row = int(item[lower["y"]])
            label = int(item[lower["label"]])
            if not (1 <= row <= rows and 1 <= col <= cols):
                raise LabelParserError(f"CSV sparse cell out of range: x={col}, y={row}")
            grid[row - 1, col - 1] = label
        return _validate_grid(grid, rows=rows, cols=cols)
    numeric = df.select_dtypes(include=["number"])
    if numeric.shape == (rows, cols):
        return _validate_grid(numeric.to_numpy(), rows=rows, cols=cols)
    raise LabelParserError(f"Unsupported CSV label format: {path}")


def get_label_parser(path_or_suffix: str | Path) -> Callable[[str | Path], np.ndarray]:
    raw = str(path_or_suffix)
    path = Path(raw)
    if raw.startswith(".") and len(path.parts) == 1:
        suffix = raw.lower()
    else:
        suffix = path.suffix.lower()
    parsers: dict[str, Callable[[str | Path], np.ndarray]] = {
        ".txt": parse_txt_label,
        ".csv": parse_csv_label,
        ".json": parse_json_label,
        ".npy": parse_npy_label,
    }
    try:
        return parsers[suffix]
    except KeyError as exc:
        raise LabelParserError(f"Unsupported label suffix: {suffix}") from exc


def parse_label(path: str | Path) -> np.ndarray:
    return get_label_parser(path)(path)
