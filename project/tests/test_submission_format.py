from __future__ import annotations

import csv

import numpy as np

from src.utils.submission import (
    flatten_grid,
    submission_columns,
    unflatten_grid,
    validate_submission_csv,
    write_submission,
)


def test_submission_columns_are_official_row_major():
    columns = submission_columns()
    assert columns[0] == "image_name"
    assert columns[1] == "row_1_col_1"
    assert columns[35] == "row_1_col_35"
    assert columns[36] == "row_2_col_1"
    assert columns[-1] == "row_20_col_35"
    assert len(columns) == 701


def test_write_submission_reorders_to_template(tmp_path):
    template = tmp_path / "template.csv"
    header = submission_columns()
    with template.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(["b.jpg", *([0] * 700)])
        writer.writerow(["a.jpg", *([0] * 700)])

    preds = np.zeros((2, 20, 35), dtype=np.int64)
    preds[0, 0, 0] = 1
    preds[1, 19, 34] = 3
    out = write_submission(["a.jpg", "b.jpg"], preds, tmp_path / "sub.csv", template_path=template)
    validate_submission_csv(out, template_path=template)

    with out.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[1][0] == "b.jpg"
    assert int(rows[1][-1]) == 3
    assert rows[2][0] == "a.jpg"
    assert int(rows[2][1]) == 1


def test_flatten_unflatten_grid_row_major():
    grid = np.arange(700, dtype=np.int64).reshape(20, 35)
    flat = flatten_grid(grid)
    assert flat[0] == grid[0, 0]
    assert flat[34] == grid[0, 34]
    assert flat[35] == grid[1, 0]
    assert np.array_equal(unflatten_grid(flat), grid)

