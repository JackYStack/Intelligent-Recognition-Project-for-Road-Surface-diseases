from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import scan_image_samples
from src.data.parsers import parse_label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="../Dataset/competition_train_20260414/train")
    parser.add_argument("--image-dir", default="images")
    parser.add_argument("--label-dir", default="labels")
    args = parser.parse_args()

    root = Path(args.root)
    samples = scan_image_samples(root / args.image_dir, root / args.label_dir, require_labels=True)
    counts = Counter()
    for sample in samples:
        grid = parse_label(sample.label_path)
        values = np.bincount(grid.reshape(-1), minlength=4)
        for cls, count in enumerate(values):
            counts[int(cls)] += int(count)
    print(json.dumps({"images": len(samples), "cell_counts": dict(counts)}, indent=2))


if __name__ == "__main__":
    main()
