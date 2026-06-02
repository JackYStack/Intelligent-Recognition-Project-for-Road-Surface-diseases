# Road Distress 35x20 Grid Classification

This project implements a PyTorch Lightning competition pipeline for fixed
20-row by 35-column grid classification.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/make_folds.py
python -m src.cli train --config configs/train_grid_convnextv2.yaml --fold 0
python -m src.cli infer --config configs/infer.yaml --ckpt path/to/best.ckpt --out outputs/submission.csv
```

Labels are mapped as `0=normal`, `1=crack`, `2=repair`, `3=markline`.
The original txt coordinate format is `BlockPos:x,y`, where `x` is the
1-based grid column and `y` is the 1-based grid row.

## Optimization Commands

Run the zero-training OOF calibration on the existing 5-fold baseline:

```powershell
.\scripts\run_optimization_ablation.ps1 -SkipTraining
```

Run the first single-fold training ablations:

```powershell
.\scripts\run_optimization_ablation.ps1 -SkipCalibration
```

Train the high-resolution three-backbone ensemble after the single-fold
ablations look better than the baseline:

```powershell
.\scripts\train_three_backbones_ensemble.ps1
```

The optimized configs use `rare_cell` sampling, class-weighted CE/Focal loss,
and 320x560 `grid_fpn` heads for ConvNeXtV2/Swin. Pseudo labels are supported
but disabled by default; enable them only in a separate experiment branch.

Useful direct CLI examples:

```bash
python -m src.cli calibrate --config configs/infer.yaml --oof-probs fold0.npy fold1.npy --oof-targets target0.npy target1.npy --phase-probs probs.npy --out-dir outputs/calibration
python -m src.cli pseudo --config configs/infer.yaml --probs outputs/calibration/probs_calibrated.npy --vote-probs fold0.npy fold1.npy fold2.npy fold3.npy fold4.npy --out-dir outputs/pseudo_phase_a
python -m src.cli ensemble --config configs/infer.yaml --inputs conv.npy swin.npy seg.npy --oof-input-groups conv_oof0.npy,conv_oof1.npy swin_oof0.npy,swin_oof1.npy seg_oof0.npy,seg_oof1.npy --oof-targets target0.npy target1.npy --out outputs/ensemble/submission.csv --out-probs outputs/ensemble/probs.npy
```
