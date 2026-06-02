from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.splitters import make_multilabel_folds, save_folds_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="../Dataset/competition_train_20260414/train")
    parser.add_argument("--image-dir", default="images")
    parser.add_argument("--label-dir", default="labels")
    parser.add_argument("--out", default="outputs/folds.csv")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260410)
    args = parser.parse_args()

    root = Path(args.root)
    rows = make_multilabel_folds(
        image_dir=root / args.image_dir,
        label_dir=root / args.label_dir,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    out = save_folds_csv(rows, args.out)
    print(out)


if __name__ == "__main__":
    main()
