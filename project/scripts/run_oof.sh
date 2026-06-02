#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/train_grid_convnextv2.yaml}"
python -m src.cli train --config "${CONFIG}" --all-folds

