# Reproducibility Notes

This repository intentionally keeps code, configs, scripts, tests, and documentation in Git, while excluding datasets, checkpoints, pretrained weights, virtual environments, and generated outputs.

本文档记录“哪些参数已经保留在 Git 中、哪些大文件需要另行准备、如何在有条件时复现主要实验”。

## 1. Git 中应保留的内容

已经适合纳入 Git 的内容：

- `project/src/`：数据、模型、loss、metric、训练、推理、融合、校准、伪标签、ONNX 导出代码。
- `project/configs/`：训练与推理 YAML，包括 ConvNeXtV2、Swin、SegFormer/PVT、FPN 优化配置。
- `project/scripts/`：fold 生成、数据扫描、消融实验、三模型训练与融合脚本。
- `project/tests/`：parser、submission、metric、FPN、weighted loss、calibration、pseudo、ensemble 测试。
- `project/README.md`：最小入口说明。
- `项目复盘与上手指南.md`：完整项目复盘和初学者上手说明。
- `deep-research-report.md`：原始研究记录。
- `竞赛规则 _ 路面病害智能识别 AI 挑战赛.html`：本地保存的规则页。

## 2. Git 中不应保留的大文件

以下内容已通过 `.gitignore` 排除：

- `Dataset/`：训练集、Phase A、Phase B 图片和压缩包。
- `project/.venv/`：本地虚拟环境。
- `project/outputs/`、`jupyterlab/road_grid_outputs/`：训练输出、OOF、推理概率、submission、日志。
- `*.ckpt`、`*.pt`、`*.pth`、`*.onnx`、`*.npy`、`*.npz`：模型和中间结果。
- `pretrained/**/*.safetensors`：预训练权重。
- `*.zip`、`*.7z`、`*.rar`：数据包和项目包。

这些文件不进 Git 是正确的。后续需要复现时，按本文档重新准备。

## 3. 需要另行准备的数据

训练集默认结构：

```text
Dataset/competition_train_20260414/train/
├─ images/
└─ labels/
```

Phase A 默认结构：

```text
Dataset/competition_public_phase_a_20260414/test_phase1/images/
Dataset/competition_public_phase_a_20260414/submission_templates/phase_a_submission_template.csv
```

Phase B 默认结构：

```text
Dataset/final_phase_b/images/
```

高性能平台示例路径：

```bash
export DATA_ROOT=~/jupyterlab/road_grid/Dataset/competition_train_20260414/train
export TEST_DIR=~/jupyterlab/road_grid/Dataset/competition_public_phase_a_20260414/test_phase1/images
export TEMPLATE=~/jupyterlab/road_grid/Dataset/competition_public_phase_a_20260414/submission_templates/phase_a_submission_template.csv
export TEST_B_DIR=~/jupyterlab/road_grid/Dataset/final_phase_b/images
export OUT=~/jupyterlab/road_grid_outputs
```

Phase B 没有模板时，所有推理和融合命令必须覆盖：

```bash
data.template_path=null
```

## 4. 需要另行准备的预训练权重

如果运行环境可以联网，timm 可自动下载权重。如果高性能平台无外网，需要手动准备以下文件：

```text
project/pretrained/convnextv2_base/model.safetensors
project/pretrained/convnextv2_tiny/model.safetensors
project/pretrained/swin_base/model.safetensors
project/pretrained/swin_tiny/model.safetensors
project/pretrained/pvt_v2_b4/model.safetensors
```

离线加载示例：

```bash
model.backbone_name=convnextv2_base
model.pretrained=true
model.backbone_kwargs.pretrained_cfg_overlay.file=/home/u2024110743/jupyterlab/road_grid/project/pretrained/convnextv2_base/model.safetensors
```

推理训练好的 checkpoint 时不需要加载预训练权重：

```bash
model.pretrained=false
```

## 5. 关键复现参数

任务固定参数：

```yaml
data:
  grid_rows: 20
  grid_cols: 35
  num_classes: 4
```

类别映射：

```text
0 = 正常
1 = 裂缝
2 = 修补
3 = 道路标线
```

标签坐标：

```text
BlockPos:x,y
x = 列, 1..35
y = 行, 1..20
grid[y-1, x-1] = class_id
```

主力训练参数：

```yaml
data:
  image_height: 640
  image_width: 1120
  sampler: rare_cell
  rare_cell_sampler:
    class1_gain: 16.0
    positive_gain: 4.0
loss:
  ce_weight: 1.0
  focal_weight: 1.0
  soft_f1_weight: 0.2
  ordinal_weight: 0.0
  focal_gamma: 2.0
  class_weights: [0.35, 3.0, 2.3, 2.6]
  focal_alpha: [0.35, 3.0, 2.3, 2.6]
train:
  max_epochs: 30
  precision: 16-mixed
  optimizer: adamw
  scheduler: cosine
  warmup_epochs: 2
  gradient_clip_val: 1.0
```

主力推理 TTA：

```yaml
infer:
  tta_hflip: true
  tta_sizes: [[640, 1120], [768, 1344]]
```

## 6. 主要实验结果记录

| 实验 | 输入尺寸 | 结果 |
| --- | --- | --- |
| ConvNeXtV2 Base FPN | `640x1120` | OOF macro-F1 mean 约 `0.8927` |
| Swin Base FPN | `640x1120` | OOF macro-F1 mean 约 `0.8974` |
| PVT | `640x1120` | OOF macro-F1 mean 约 `0.8968` |
| ConvNeXt + Swin 融合 | `640x1120` | OOF macro-F1 约 `0.9017` |

ConvNeXt Base fold 结果：

```text
fold_0 0.8684399692248674 0.9551836734693877
fold_1 0.8816121828247245 0.970599647266314
fold_2 0.9117722132669325 0.9811576354679803
fold_3 0.9006221947405921 0.9800850762141085
fold_4 0.9012358233328077 0.9791058069112932
mean   0.892736476677985
```

Swin Base fold 结果：

```text
fold_0 0.8849645871261174 0.9596512059369202
fold_1 0.8949479248332244 0.9735485008818342
fold_2 0.908515970221057  0.9804468684025335
fold_3 0.8960974363725331 0.9790287132222616
fold_4 0.9025157073231127 0.9795760598503741
mean   0.8974083251752087
```

PVT fold 结果：

```text
fold_0 0.8718392179934273 0.9519925788497217
fold_1 0.8975220924858265 0.9736014109347443
fold_2 0.9100043839861263 0.9802357494722027
fold_3 0.89614319114895   0.9786175115207373
fold_4 0.9083760779346035 0.9810509440684004
mean   0.8967769927097867
```

## 7. 最小复现流程

```bash
cd ~/jupyterlab/road_grid/project
conda activate pytorch-2.1.1

export DATA_ROOT=~/jupyterlab/road_grid/Dataset/competition_train_20260414/train
export OUT=~/jupyterlab/road_grid_outputs

python scripts/make_folds.py \
  data.root=$DATA_ROOT \
  output_path=$OUT/folds.csv

python -m src.cli train \
  --config configs/train_grid_convnextv2_fpn_320x560.yaml \
  --fold 0 \
  output_dir=$OUT/reproduce_convnext_fold0 \
  data.root=$DATA_ROOT \
  data.folds_path=$OUT/folds.csv \
  data.image_height=640 \
  data.image_width=1120 \
  data.batch_size=8 \
  data.val_batch_size=8 \
  data.num_workers=8 \
  model.backbone_name=convnextv2_base \
  train.accelerator=gpu \
  train.devices=1 \
  train.precision=16-mixed
```

## 8. Git 使用建议

首次提交后，如果要推到 GitHub/Gitee：

```bash
git remote add origin <your-repo-url>
git branch -M main
git push -u origin main
```

如果远端平台提示文件过大，先运行：

```bash
git status --short
git ls-files
```

确认没有误加入：

- `Dataset/`
- `.venv/`
- `outputs/`
- `jupyterlab/`
- `*.ckpt`
- `*.safetensors`
- `*.npy`

