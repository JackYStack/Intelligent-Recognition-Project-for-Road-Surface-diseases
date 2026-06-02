# Intelligent Recognition Project for Road Surface Diseases

这是一个面向“路面病害智能识别 AI 挑战赛”的完整计算机视觉竞赛工程。项目目标是对路面图片进行固定 `20 x 35` 网格四分类识别，并生成符合比赛格式的 submission CSV。

本仓库保留了代码、配置、脚本、测试和复盘文档；数据集、训练 checkpoint、预训练权重和推理结果未上传，避免仓库体积过大。复现实验所需的路径、权重文件名和关键参数已记录在 [REPRODUCIBILITY.md](REPRODUCIBILITY.md) 与 [项目复盘与上手指南.md](项目复盘与上手指南.md) 中。

## 项目特点

- 固定 `20 x 35` 网格预测，每张图片输出 `700` 个 cell 的类别。
- 四分类标签：`0=正常`、`1=裂缝`、`2=修补`、`3=道路标线`。
- 支持 `txt/csv/json/npy` 标签解析，统一输出 `(20, 35)` 网格。
- 支持 ConvNeXtV2、Swin、SegFormer/PVT 等多模型路线。
- 支持普通 `grid` head 与多尺度 `grid_fpn` head。
- 支持 5-fold、OOF、AMP、DDP、checkpoint、early stopping。
- 支持 weighted CE、Focal、Soft-F1、Ordinal loss 组合。
- 支持 rare-cell sampler，增强少数类尤其是裂缝类别学习。
- 支持 TTA、class-bias calibration、OOF 加权 ensemble、伪标签生成。
- 支持 `train`、`validate`、`infer`、`ensemble`、`calibrate`、`pseudo`、`export_onnx` CLI。
- 内置 submission 格式校验、metric fallback、单元测试和复现实验记录。

## 任务定义

比赛将每张路面图片划分为固定网格：

```text
20 rows x 35 cols = 700 cells
```

模型需要对每个 cell 输出一个类别：

| 类别 id | 含义 |
| --- | --- |
| `0` | 正常 |
| `1` | 裂缝 |
| `2` | 修补 |
| `3` | 道路标线 |

模型输出必须严格对齐：

```text
[B, 4, 20, 35]
```

提交 CSV 列格式：

```text
image_name,row_1_col_1,row_1_col_2,...,row_20_col_35
```

原始 `txt` 标签中的坐标规则非常关键：

```text
BlockPos:x,y
x = 列, 1..35
y = 行, 1..20
grid[y-1, x-1] = class_id
```

如果把 `x/y` 写反，训练、评估和提交都会整体错位。

## 仓库结构

```text
.
├─ project/
│  ├─ configs/              # YAML 配置
│  ├─ notebooks/            # EDA notebook
│  ├─ scripts/              # 数据扫描、fold、训练与融合脚本
│  ├─ src/
│  │  ├─ data/              # Dataset、label parsers、transforms、splitters
│  │  ├─ losses/            # Focal、Soft-F1、Ordinal
│  │  ├─ metrics/           # competition metric 与 confusion matrix
│  │  ├─ models/            # timm backbones、grid head、FPN head、seg head
│  │  ├─ pipelines/         # train、infer、ensemble、calibrate、pseudo、onnx
│  │  └─ utils/             # seed、checkpoint、submission
│  ├─ tests/                # 单元测试
│  ├─ README.md             # 工程内快速入口
│  ├─ requirements.txt
│  └─ pyproject.toml
├─ REPRODUCIBILITY.md       # 复现参数、大文件说明、实验结果
├─ 项目复盘与上手指南.md      # 完整中文复盘和初学者上手说明
├─ deep-research-report.md  # 研究记录
└─ README.md                # 当前 GitHub 首页文档
```

## 环境要求

推荐环境：

- Python `3.11`
- PyTorch `2.1+`
- Lightning `2.2+`
- timm `1.0+`
- Albumentations `1.4+`

安装依赖：

```bash
cd project
pip install -r requirements.txt
```

如果需要安装 CUDA 版 PyTorch，请根据本机 CUDA 版本选择官方源。例如：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

高性能平台实测环境：

```text
GPU: NVIDIA A800-SXM4-80GB
Python: 3.11.5
torch: 2.1.1
torch cuda: 11.8
```

如果 `torch 2.1.1` 遇到 NumPy 2.x 兼容问题，可降级：

```bash
pip install "numpy<2"
```

## 数据准备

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

本仓库不包含数据集。下载或解压数据后，可以通过 CLI 覆盖路径：

```bash
data.root=/path/to/train
data.test_image_dir=/path/to/test/images
data.template_path=/path/to/submission_template.csv
```

Phase B 如果没有官方模板，应设置：

```bash
data.template_path=null
```

## 快速开始

进入工程目录：

```bash
cd project
```

生成 folds：

```bash
python scripts/make_folds.py
```

训练单个 fold：

```bash
python -m src.cli train \
  --config configs/train_grid_convnextv2.yaml \
  --fold 0
```

推理：

```bash
python -m src.cli infer \
  --config configs/infer.yaml \
  --ckpt path/to/best.ckpt \
  --out outputs/submission.csv
```

融合多个概率文件：

```bash
python -m src.cli ensemble \
  --config configs/infer.yaml \
  --inputs conv.npy swin.npy pvt.npy \
  --weights 0.4 0.35 0.25 \
  --out outputs/ensemble_submission.csv \
  --out-probs outputs/ensemble_probs.npy
```

## CLI 功能

```bash
python -m src.cli train --config configs/train_grid_convnextv2.yaml --fold 0
python -m src.cli train --config configs/train_grid_convnextv2_fpn_320x560.yaml --all-folds
python -m src.cli validate --config configs/train_grid_convnextv2_fpn_320x560.yaml --ckpt path/to/best.ckpt --fold 0
python -m src.cli infer --config configs/infer.yaml --ckpt path/to/best.ckpt --out outputs/submission.csv
python -m src.cli ensemble --config configs/infer.yaml --inputs a.npy b.npy --out outputs/ensemble.csv
python -m src.cli calibrate --config configs/infer.yaml --oof-probs fold0.npy fold1.npy --oof-targets y0.npy y1.npy --phase-probs probs.npy
python -m src.cli pseudo --config configs/infer.yaml --probs outputs/probs.npy --vote-probs fold0.npy fold1.npy fold2.npy fold3.npy fold4.npy
python -m src.cli export_onnx --config configs/infer.yaml --ckpt path/to/best.ckpt --out outputs/model.onnx
```

所有 YAML 配置都支持 `key=value` 覆盖。例如：

```bash
python -m src.cli train \
  --config configs/train_grid_convnextv2_fpn_320x560.yaml \
  --fold 0 \
  output_dir=/path/to/outputs/convnext_fold0 \
  data.root=/path/to/Dataset/competition_train_20260414/train \
  data.folds_path=/path/to/outputs/folds.csv \
  data.image_height=640 \
  data.image_width=1120 \
  data.batch_size=8 \
  train.accelerator=gpu \
  train.devices=1
```

## 主力训练配置

本项目后期主力方案使用：

- 输入尺寸：`640 x 1120`
- 模型头：`grid_fpn`
- loss：weighted CE + Focal + `0.2 * Soft-F1`
- sampler：`rare_cell`
- 推理：hflip TTA + multi-size TTA
- 融合：5-fold ensemble + 多 backbone ensemble

核心配置示例：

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
  focal_gamma: 2.0
  class_weights: [0.35, 3.0, 2.3, 2.6]
  focal_alpha: [0.35, 3.0, 2.3, 2.6]
train:
  max_epochs: 30
  precision: 16-mixed
  optimizer: adamw
  scheduler: cosine
```

## 实验结果记录

以下是本轮工程中记录的 OOF 结果，真实榜分不在仓库中臆测补写。

| 模型 | 输入尺寸 | 头部 | OOF macro-F1 约值 |
| --- | --- | --- | --- |
| ConvNeXtV2 Base | `640x1120` | `grid_fpn` | `0.8927` |
| Swin Base | `640x1120` | `grid_fpn` | `0.8974` |
| PVT | `640x1120` | `grid_fpn/segformer` 配方 | `0.8968` |
| ConvNeXt + Swin 融合 | `640x1120` | 概率融合 | `0.9017` |

Phase B 输出检查记录：

```text
CSV shape: (800, 701)
value range: 0..3
```

ConvNeXt 5-fold B 集类别占比：

| class | ratio |
| --- | --- |
| `0` | `88.396%` |
| `1` | `3.029%` |
| `2` | `4.754%` |
| `3` | `3.820%` |

## 大文件与复现说明

`.gitignore` 已排除：

- 数据集：`Dataset/`
- 决赛数据包：`*.zip`、`*.7z`
- 虚拟环境：`.venv/`
- 训练输出：`outputs/`、`jupyterlab/`
- checkpoint：`*.ckpt`、`*.pt`、`*.pth`
- 预训练权重：`*.safetensors`
- 概率和中间结果：`*.npy`、`*.npz`

离线预训练权重建议放置位置：

```text
project/pretrained/convnextv2_base/model.safetensors
project/pretrained/convnextv2_tiny/model.safetensors
project/pretrained/swin_base/model.safetensors
project/pretrained/swin_tiny/model.safetensors
project/pretrained/pvt_v2_b4/model.safetensors
```

如果高性能平台无网络，可通过配置覆盖本地权重：

```bash
model.backbone_name=convnextv2_base
model.pretrained=true
model.backbone_kwargs.pretrained_cfg_overlay.file=/path/to/project/pretrained/convnextv2_base/model.safetensors
```

## 测试

运行单元测试：

```bash
cd project
pytest
```

测试覆盖重点：

- 标签 parser 与 `BlockPos:x,y` 坐标映射。
- submission 列名、顺序和值域。
- metric flatten 顺序。
- `grid_fpn` 输出形状。
- weighted loss、calibration、pseudo、ensemble 逻辑。

## 推荐阅读顺序

第一次接触本项目，建议按这个顺序阅读：

1. [README.md](README.md)：了解项目整体。
2. [project/README.md](project/README.md)：查看最小工程入口。
3. [REPRODUCIBILITY.md](REPRODUCIBILITY.md)：准备数据、权重和复现参数。
4. [项目复盘与上手指南.md](项目复盘与上手指南.md)：完整理解项目建立、优化和决赛推理过程。
5. `project/src/cli.py`：理解所有命令入口。
6. `project/configs/`：理解训练与推理配置。

## 经验总结

这个项目的核心经验是：CV 竞赛不能只追求“模型能跑”，还要保证数据格式、坐标映射、OOF 评估、submission 展开顺序和复现实验记录都可靠。

本轮最大瓶颈是 class 1 裂缝识别。早期 baseline 中裂缝几乎不被预测，后续通过 class-weighted loss、rare-cell sampler、FPN、多分辨率 TTA 和多模型融合，显著提升了少数类表现。

最终形成的标准流程可以复用于类似固定网格分类或弱监督分割比赛：

```text
确认数据格式 -> 生成 folds -> 单 fold smoke -> 5-fold 训练 -> OOF 分析 -> Phase 推理 -> 5-fold 融合 -> 多模型融合 -> CSV 检查 -> 提交
```
