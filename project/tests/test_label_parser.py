from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.parsers import LabelParserError, parse_label


def test_txt_parser_maps_x_y_to_row_col(tmp_path):
    label = tmp_path / "sample.txt"
    label.write_text(
        "\n".join(
            [
                "image Width:3568",
                "image height:2048",
                "Width split count:35",
                "Height split count:20",
                "Bad_CrackBlockCount:1",
                "Bad_CrackBlockPos:35,20",
                "Bad_RepairBlockCount:1",
                "Bad_RepairBlockPos:1,1",
                "MarklineBlockCount:1",
                "MarklineBlockPos:2,1",
            ]
        ),
        encoding="utf-8",
    )
    grid = parse_label(label)
    assert grid.shape == (20, 35)
    assert grid[19, 34] == 1
    assert grid[0, 0] == 2
    assert grid[0, 1] == 3


def test_parser_factory_supports_csv_json_npy(tmp_path):
    grid = np.zeros((20, 35), dtype=np.int64)
    grid[3, 4] = 2
    grid[19, 34] = 3

    npy = tmp_path / "label.npy"
    np.save(npy, grid)
    assert np.array_equal(parse_label(npy), grid)

    js = tmp_path / "label.json"
    js.write_text(json.dumps({"grid": grid.tolist()}), encoding="utf-8")
    assert np.array_equal(parse_label(js), grid)

    csv_path = tmp_path / "label.csv"
    pd.DataFrame(grid).to_csv(csv_path, index=False)
    assert np.array_equal(parse_label(csv_path), grid)


def test_txt_parser_rejects_count_mismatch_and_out_of_range(tmp_path):
    mismatch = tmp_path / "mismatch.txt"
    mismatch.write_text("Bad_CrackBlockCount:2\nBad_CrackBlockPos:1,1\n", encoding="utf-8")
    with pytest.raises(LabelParserError):
        parse_label(mismatch)

    bad_coord = tmp_path / "bad_coord.txt"
    bad_coord.write_text("Bad_CrackBlockCount:1\nBad_CrackBlockPos:36,1\n", encoding="utf-8")
    with pytest.raises(LabelParserError):
        parse_label(bad_coord)

