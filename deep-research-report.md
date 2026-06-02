# InfraCup 路面损伤检测竞赛实施蓝图

基于官方规则入口与你上传的 README，我判断这更像**固定 35×20 网格的四分类结构化预测**，最优先应走 **PyTorch + 预训练视觉骨干 + 网格头/弱监督分割头** 路线，而不是常规目标检测。先做**单次前向的全图网格基线**，再做 **SegFormer / ConvNeXt V2 / Swin / DINOv2** 多折集成，用严格本地复现评测与模板写回流程去稳住 Macro-F1。citeturn0view0turn5view0 fileciteturn0file0

## 任务判定与关键假设

本文以官方 rules 页作为正式规则入口；你上传的 README 则给出了当前最可操作的数据规模、模板结构、网格顺序与评分线索。需要先说明一个边界：在当前检索环境里，rules 页能确认是“路面损伤检测竞赛”的官方规则入口，但正文没有被完整展开，因此凡涉及**外部数据是否允许、伪标签是否允许、提交次数限制、是否允许额外后处理/集成**等硬条款，我都明确标为“规则页未完整展开，需二次核验”。citeturn0view0turn5view0 fileciteturn0file0

**1）任务类型与评价指标**

README 明确写到：训练集含 2000 张图像与 2000 个对应标签文件；测试集分为 Test Set A 200 张、Test Set B 800 张；提交为逐行对应测试图像的 CSV，每张图像要填固定的 700 个网格标签，网格为 35×20，标签值范围 0 到 3；排行榜主指标是 Macro-F1，Accuracy 作为辅助指标。由这一输出接口推断，赛题最自然的建模方式不是“可变数量目标”的检测，而是**固定位置的多类网格预测**，本质上最接近“粗粒度语义分割”或“cell-level 多分类”。fileciteturn0file0

这里有一个非常关键的工程细节：如果你把每张图像的 700 个格子当作一个二维标签矩阵直接送进 `accuracy_score`，`scikit-learn` 在多标签输入上会计算 **subset accuracy**，即要求该样本整行标签完全一致才算对，这通常与竞赛里“逐格统计”的 Accuracy 不是一回事。因此，**本地评测必须优先直接调用官方 `backend/scoring.py`；如果你只是临时用 sklearn 验证，一定先把所有图像的 700 格展平成一维，再算 Macro-F1 和 Accuracy。** `f1_score` 文档说明 F1 的定义与 averaging 方式，`accuracy_score` 文档则明确指出多标签输入会走 subset accuracy。fileciteturn0file0 citeturn29search0turn29search1

**2）数据规模、标签类型、数据格式、划分与不平衡**

如果训练标签与提交模板共享同一 35×20 网格定义，那么训练集理论上包含约 **2000 × 700 = 140 万个 cell 监督信号**；这说明你虽然只有 2000 张图像，但并不一定是“样本极少”的典型全图分类问题，而更像一个**有结构的小样本 dense prediction 任务**。不过，README 只说“2000 个对应标签文件”，并没有写出标签文件的扩展名、列格式、是否就是 700 列平铺、是否还有额外元信息、类语义分别是什么，这些都必须列为不明确项。fileciteturn0file0

提交模板的 700 个输出列按照**先行后列**排列：`row1_col1 ... row1_col35, row2_col1 ... row20_col35`。这意味着你的网络输出层最好天然对齐为 `20 × 35 × 4`，或者在更高分辨率 dense logits 上做**自适应池化/区域池化**后再映射到 20×35，而不要在最后阶段再做复杂的索引拼接；这样更少出错，也更容易和模板逐列对齐。fileciteturn0file0

由于排行榜主分数是 Macro-F1，而不是单纯 Accuracy，类别不平衡几乎肯定是核心难点之一：Macro-F1 会给各类近似同等权重，少数类拉跨时会比 Accuracy 更快暴露问题。README 没给出类频次，所以**“数据不平衡是否严重”目前属于 md 文件中未包含/不明确**；你必须先解析全部训练标签，统计总体类分布、每图 rare-class 比例，以及是否存在“某些类只集中在少数图像”的情况。理论上可以先用 `compute_class_weight` 的 balanced 公式作为初始权重，再根据 OOF 结果回调。fileciteturn0file0 citeturn24search3turn29search0

下表把目前能确定与不能确定的点分开列出；凡写“md文件中未包含/不明确”，都表示 README 没有给出明文定义，而不是这项不重要。fileciteturn0file0 citeturn5view0

| 项目 | 当前判断 | 备注与处理方式 |
|---|---|---|
| 任务范式 | 固定网格四分类结构化预测 | 由 35×20、700 列、0–3 标签、模板顺序推断 |
| 主指标 | Macro-F1 | Accuracy 是辅助指标 |
| 训练规模 | 2000 图 + 2000 标签文件 | 若每图同构为 700 cell，则约 140 万 cell 标签 |
| 测试规模 | A=200，B=800 | 已知 |
| 标签语义 | **md文件中未包含/不明确** | 0/1/2/3 是类别还是等级，README 未解释 |
| 标签文件格式 | **md文件中未包含/不明确** | CSV / JSON / TXT / NPY 均有可能 |
| 原图分辨率、通道、拍摄模式 | **md文件中未包含/不明确** | 必须先写脚本扫描 |
| 训练/验证官方划分 | **md文件中未包含/不明确** | 建议自建 5-fold，必要时 GroupKFold |
| 类别不平衡程度 | **md文件中未包含/不明确** | 先全量统计 cell 分布 |
| 外部数据、伪标签、提交次数、集成限制 | **规则页未完整展开，需二次核验** | 默认先按“最保守合规”执行 |

## 框架选型与模型路线

**3）推荐的深度学习框架与生态**

我会把主栈压在 **PyTorch**。官方安装页在当前检索结果里给出的 latest stable 是 2.7.0，要求 Python 3.10+；PyTorch 文档站当前已经滚动到 2.11 文档线，说明版本演进很快，所以竞赛里更适合选一个**你机器上 CUDA 最稳定的 2.x 组合**，而不是盲追最新。PyTorch 原生支持 AMP、DDP、FSDP，适合这种“需要自定义 35×20 输出头、又要灵活切 backbone/decoder”的竞赛工程。citeturn7search3turn25search22turn25search12turn25search5turn25search6

工程上我建议的首选组合是：**Python 3.11 + PyTorch 2.7.x/已验证 2.x + Lightning 2.6.x + timm 1.0.26 + transformers 5.7.0 + onnxruntime-gpu 1.25.1**。其中 `timm` 提供 700+ 预训练视觉模型，特别适合快速切换 ConvNeXt、Swin、EfficientNet 等骨干；`transformers` 支持 PyTorch / TensorFlow / JAX 三栈互操作，也覆盖了 Swin、SegFormer、DINOv2、Mask2Former 等常用视觉模型；Lightning 则把 checkpoint、early stopping、logger、CLI 和多卡训练做了工程封装。citeturn11search2turn11search16turn15search0turn15search1turn15search2turn25search3turn25search7

如果你已经是 TensorFlow/Keras 原生团队，可以把 **TensorFlow 2.20** 作为备选；如果你团队本来就用 JAX/Flax，当前官方生态也明确支持 JIT、并行化和加速器计算，最新检索到的 JAX 发布线已到 0.10.0。不过，对这道题来说，TensorFlow 和 JAX 都不是“第一性最优解”：一方面，竞赛最需要的是**灵活改头、快速换 backbone、踩成熟预训练权重**；另一方面，导出到 ONNX / 走 entity["company","Microsoft","software company"] ONNX Runtime、再接 entity["organization","NVIDIA","gpu company"] TensorRT 的部署链，通常也是 PyTorch 更省心。citeturn7search2turn8search8turn8search13turn9search7turn10search3turn10search15

辅助生态里，图像增强优先用 `albumentations`；若你考虑 `AlbumentationsX`，要注意其文档与 PyPI 信息里写明了 AGPL/商业双许可，竞赛阶段本地实验问题不大，但如果后续代码沉淀到商用项目，最好先核对许可证。分割类实验可用来自 entity["organization","OpenMMLab","cv open source org"] 的 MMSegmentation，检测/实例分割可选 Detectron2；实验追踪则推荐 TensorBoard 或 W&B。citeturn9search1turn15search3turn15search7turn23search0turn23search1turn23search2turn23search3turn23search36

给 vibe coding 的最短框架初始化提示词可以直接这样写：

```text
用 Python 3.11 + PyTorch + LightningCLI 搭一个竞赛工程骨架，任务是固定 35x20 网格四分类。要求支持 timm backbones、Albumentations、5-fold、AMP、DDP、OOF 推理、模板写回 submission.csv、ONNX 导出。
```

**4）候选模型架构与算法**

结合“固定 35×20 输出”和“Macro-F1 优先”这两个约束，我建议把建模路线分成三层：

第一层是**单次前向的全图网格头**：整图进 backbone，输出多尺度特征，经过 FPN/UPer-style neck 后，直接产生 `20×35×4` logits。这是最稳、最容易与模板对齐的主线。

第二层是**弱监督分割/粗分割路线**：把每个 cell 标签扩展为 grid mask，训练 SegFormer / U-Net / DeepLabV3+ / Mask2Former 一类 dense predictor，然后再池化回 20×35。它更适合标签本质上对应局部区域、而不是单点属性的情况。

第三层是**局部 cell 分类或 ROI refinement 路线**：如果训练标签真的就是逐格标注，那么你可以把每张图拆成 700 个 cell 样本，或更优雅地在整图特征图上用固定网格框做 ROI Align，把每格分类。这类方法常常对小样本竞赛很强，因为它把 2000 张图扩展成了海量局部监督，但一定要**先按图像切 fold，再生成 cell 样本**，否则数据泄露会非常严重。fileciteturn0file0

从骨干与解码器角度看，ConvNeXt V2 是现代纯卷积家族，参数范围从 3.7M 到 650M；Swin 用 shifted windows 做层次化 Transformer，官方表中 T/S/B/L 约为 28M/50M/88M/197M；SegFormer 是无位置编码、轻量 MLP decoder 的高效分割家族，公开结果里 B0 约 3.8M、B4 64M、B5 84.7M；来自 entity["organization","Meta","ai company"] 的 DINOv2 公开仓库提供了 21M / 86M / 300M / 1.1B 的 ViT-S/B/L/g 预训练骨干，并强调这些特征往往只接线性头就能在很多视觉任务上工作。对这道题来说，**ConvNeXt V2 / Swin 更适合做主力 backbone，SegFormer 更适合做分割主线，DINOv2 更适合做小数据迁移增强器或蒸馏教师。** citeturn17search30turn27search21turn19search0turn18search3turn20search4turn20search6turn22view0

下面这张表是我建议你优先排队尝试的候选模型。表中“参数量”为**家族代表值或公开变体范围**；对没有统一 canonical 参数量的经典模型，我会明确写“与 encoder 绑定”。参数范围、预训练可用性与架构特征分别参考原始论文、官方实现与 entity["organization","Hugging Face","ml platform"] 文档。citeturn17search30turn19search0turn20search4turn20search6turn22view0turn14search2turn14search3turn13search2turn11search22

| 模型名 | 任务适配性 | 优点 | 缺点 | 参数量 | 预训练可用性 | 示例提示词 |
|---|---|---|---|---|---|---|
| ConvNeXt V2 + Grid Head | **最高**，最适合固定网格多分类 | 卷积归纳偏置强，小数据更稳，导出部署顺手 | 全局依赖略弱于大型 Transformer | 3.7M–28M 起步，家族可扩到 650M | 强 | “用 convnextv2_tiny 做 backbone，接 FPN + AdaptiveAvgPool2d((20,35)) + 1×1 conv 输出 4 类 logits，写成 LightningModule。” |
| Swin-T/S + Grid Head | **很高**，尤其适合多尺度局部纹理 | 分层 Transformer、窗口注意力、高分辨率友好 | 比同级 ConvNeXt 更吃显存，窗口配置敏感 | 28M / 50M / 88M / 197M | 强 | “实现 swin-tiny 多尺度特征抽取，stage2-4 进 FPN，输出 20×35×4；支持 layer-wise lr decay。” |
| SegFormer-B0/B2/B5 | **很高**，最适合粗分割/弱监督分割 | 无位置编码、解码头轻、对分辨率变化鲁棒 | 需要 mask 扩展或 grid pooling；B5 显存吃紧 | 3.8M / 24.8M / 84.7M 量级 | 强 | “把 cell 标签扩成伪 mask，训练 SegFormer-B2，最后对 logits 做 grid pooling 并导出 submission。” |
| DINOv2 ViT-B/L + Grid Head | **中高**，适合小数据迁移与蒸馏 | 通用视觉特征强，冻结或半冻结很划算 | 全量微调昂贵，大模型推理慢 | 86M / 300M（家族含 21M 与 1.1B） | 强 | “先冻结 DINOv2-B 五个 epoch，只训练 grid head；再逐层解冻并做 discriminative LR。” |
| U-Net / DeepLabV3+ | **中高**，经典强基线 | 易 debug、局部细节表现好、教程多 | 全局建模与现代 backbone 通常稍弱 | 与 encoder 强绑定 | encoder 预训练通常可用 | “先做 ResNet50-DeepLabV3+ 弱监督基线，验证 grid mask 是否优于直接网格头。” |
| Mask2Former | **中**，适合你确认标签更像区域而非单点属性时 | 通用分割能力强，研究上很强 | 这题只有 4 类且输出很粗，可能有点过重 | 与 backbone 强绑定，通常中大模型 | 强 | “实现 Mask2Former + Swin/ConvNeXt，输入伪 mask 监督，输出 dense logits 后池化到 35×20。” |

如果你只能做三条主线，我建议排优先级为：**ConvNeXt V2 Tiny 网格头 → SegFormer-B2 → Swin-T 网格头**。如果你还有第四条，就加 **DINOv2-B 冻结/半冻结版** 作为迁移或教师模型。U-Net / DeepLabV3+ 更适合作为**可复现、可 debug 的 sanity baseline**；Mask2Former 则更像冲榜型加分项，而不是首个开工项。citeturn27search2turn27search28turn11search15turn20search9turn22view0turn14search2turn14search3turn13search27

如果 0–3 在真实标签语义上是**等级**而不是单纯无序类别，那么我建议把一条分支切到 CORAL/CORN 这类 ordinal loss。原始论文指出，CORAL/CORN 利用类间顺序信息，能在有序标签任务上比普通多分类更一致；但前提是你先确认 `0<1<2<3` 真的代表严重度递增。若 README 或真实标签说明做不到这一点，就不要强上 ordinal。citeturn26search1turn26search0turn26search18

每条模型路线都可以配一个可复制的 vibe coding 短提示：

- ConvNeXt V2 路线：  
  `实现一个用于固定 35x20 网格四分类的 ConvNeXtV2-Tiny 模型，backbone 用 timm，head 用 FPN + adaptive pooling，loss 用 weighted CE + focal，支持 AMP/DDP/5-fold。`

- Swin 路线：  
  `实现 Swin-Tiny 网格分类器，保留多尺度 stage features，加入 layer decay 和 EMA，输出严格对齐 row1_col1 到 row20_col35。`

- SegFormer 路线：  
  `把 cell 标签扩展成 20x35 的弱监督 mask，再上采样到训练尺寸，训练 SegFormer-B2，验证后把 dense logits 池化回 35x20 提交。`

- DINOv2 路线：  
  `实现 DINOv2-B 冻结特征提取器 + 轻量 grid head，先 head-only 训练再逐层解冻；导出 OOF 特征用于 stacking。`

- DeepLab/U-Net 路线：  
  `做一个最小可复现实验：ResNet50-DeepLabV3+ 与 U-Net 两个 baseline，共享同一 dataset / metrics / submission writer。`

- Mask2Former 路线：  
  `实现弱监督 Mask2Former，输入伪 mask 监督，输出 dense logits 与 pooled logits 两个分支，比较哪个更贴近 Macro-F1。`

## 数据工程与训练策略

**5）数据预处理与增强策略**

这题最容易被忽视、但我认为非常重要的一点，是**输入尺寸应该尽量贴合 35:20 的网格宽高比**。35/20 = 1.75，所以如果你不知道原图尺寸，首轮就不要把所有图片粗暴拉成 224×224 或 512×512 正方形；更合理的是选 896×512、1120×640、1408×800 这种接近 1.75 的分辨率，让 cell 几何关系尽量不扭曲。因为模板输出的空间结构已经被规则钉死，保持空间形状本身就是先验。fileciteturn0file0

增强建议分三档。第一档是**保守几何增强**：resize、轻微 random resized crop、微小 perspective/shift、轻度横向翻转。第二档是**成像增强**：brightness/contrast、gamma、color jitter、Gaussian blur、motion blur、JPEG 压缩、轻度 sharpen。第三档是**强增强**：random erasing / coarse dropout、局部 cutout、噪声叠加。对这类路面图像，我默认**禁用垂直翻转与大角度旋转**，除非 md 样例明确证明它们不会破坏语义。`albumentations` 官方文档给了分类与分割两种同步增强管线写法，正适合把“图像”和“grid mask”一起变换。citeturn9search5turn9search8turn15search3

如果你走弱监督分割路线，最简单的伪 mask 制作方式是：把每个 `row_i_col_j` 的标签直接铺满对应 cell 的像素区域，得到一个 4 类粗 mask；训练时允许网络输出更细的边界，但 loss 仍由粗网格监督。这个方法不需要额外标注，而且与固定模板完全一致。若你走全图网格头路线，则建议在最后一层之前保留比 20×35 更高的特征分辨率，再通过 `AdaptiveAvgPool2d((20,35))` 或 grid-aligned ROI pooling 汇聚，这会比“一开始就把图缩到极小分辨率”更稳。fileciteturn0file0

类不平衡处理上，建议从三件事同时做起：其一，用全量 cell 标签统计类频次并初始化 class weights；其二，做**image-level rare-class sampler**，让包含稀有类 cell 的图像能够更常出现在 batch 里；其三，尝试轻度 label smoothing。`compute_class_weight` 文档给了 balanced 公式；Macro-F1 的定义说明了它本来就会给各类别相对均匀的关注，所以训练损失也应该对应地往“照顾少数类”方向走。citeturn24search3turn29search0

如果真实标签语义是等级型 0–3，你还可以把 augmentation 与 loss 调到“更稳重”的方向：减少过强 mixup/cutmix，转而增加轻微噪声、亮度波动与局部遮挡，因为 ordinal 问题里“边界样本”通常比“强混合样本”更有价值。若语义无序，则 CE/Focal + 常规强增强即可。citeturn26search0turn26search1

一个非常实用的增强提示词可以直接复制：

```text
为固定网格四分类任务写一个 Albumentations transform 工厂：train 使用保持宽高比的 resize、轻微 crop、brightness/contrast、gamma、blur、jpeg compression、coarse dropout；val 只做 deterministic resize + normalize；如果提供 mask，则保证图像和 mask 同步增强。
```

**6）训练策略与超参数**

训练目标函数上，我建议按优先级尝试这三类：

第一，**weighted cross entropy** 作为最稳 baseline。  
第二，**weighted CE + focal loss**，专门处理少数类和 hard examples。  
第三，若本地曲线显示 CE 的 val loss 在降但 Macro-F1 不涨，可加入**soft macro-F1 surrogate** 作为辅损失。  

若标签可证明有序，再开 **CORN/CORAL** 分支。citeturn24search3turn26search0turn26search1

优化器首选 **AdamW**。学习率调度优先 **cosine + warmup**；小数据下 warmup 通常不用太长，5%–10% 总步数够了。ConvNeXt V2 官方训练配方对 Tiny 使用了 AMP、较强的正则和增强；你不需要照抄它在 ImageNet 上的大训练时长，但可以把它当作上限先验：竞赛里通常从 **50–120 个 epoch** 起步更实际。对 DINOv2 这类大 backbone，最好采用**分层学习率**：head 比 backbone 大一到两个数量级。citeturn27search9turn25search12turn22view0

混合精度应默认开启。PyTorch 官方 AMP 文档说明了 `autocast`/`GradScaler` 的标准用法；多卡时优先 DDP，特别大的模型再用 FSDP。对这道题，除非你直接上 DINOv2-L、Mask2Former 大版本或超高分辨率训练，否则单机多卡 DDP 已经足够；FSDP 更像“你想塞更大模型/更大 batch 时”的保险阀。Lightning 的 EarlyStopping callback 适合直接监控 `val_macro_f1`。citeturn25search12turn25search6turn25search5turn25search3turn25search7

我建议首轮超参从下面这组“不会太离谱”的范围开始：

| 项目 | 推荐起点 | 搜索范围 |
|---|---:|---:|
| 学习率 lr | 3e-4 | 1e-5 ～ 1e-3 |
| weight decay | 0.05 | 0.01 ～ 0.1 |
| batch size | 8 或 16 | 依显存调 |
| warmup ratio | 0.05 | 0 ～ 0.1 |
| drop path | 0.1 | 0 ～ 0.3 |
| label smoothing | 0.05 | 0 ～ 0.1 |
| focal gamma | 1.5 | 1.0 ～ 3.0 |
| rare-class oversample | 1.5x | 1.0x ～ 3.0x |
| 输入尺寸 | 1120×640 | 896×512 / 1120×640 / 1408×800 |

更细地说：  
对于 **ConvNeXt V2 Tiny 网格头**，我会先用 `lr=3e-4, wd=0.05, batch=16, epochs=80`；  
对于 **Swin-T**，常把 `lr` 再压低一点，例如 `2e-4`；  
对于 **SegFormer-B2**，如果是从公开预训练 checkpoint 全量微调，我会优先试 `5e-5 ~ 1e-4`；  
对于 **DINOv2-B**，先 `head=1e-3, backbone=1e-5` 冻结 3–5 epoch，再逐层解冻。citeturn27search9turn20search9turn22view0

模型集成方面，我建议把预算留给**多折 + 多架构小多样性**，而不是盲目追单个超大模型。实际可行的组合是：`5-fold ConvNeXtV2-Tiny + 5-fold SegFormer-B2 + 5-fold Swin-T`，最后按 OOF Macro-F1 做加权 soft-vote。对 Macro-F1 来说，**校准一致性**通常比单模型再抠 0.05 分 val loss 更重要。fileciteturn0file0

给训练阶段的 vibe coding 提示词可以这样写：

```text
请根据固定 35x20 网格四分类任务实现训练配置：
- optimizer: AdamW
- scheduler: cosine with warmup
- loss: weighted CE + focal，可选 soft macro-f1 辅损失
- precision: bf16/fp16 AMP
- strategy: 单卡/多卡 DDP 自动切换
- callbacks: ModelCheckpoint + EarlyStopping(monitor=val_macro_f1, mode=max)
- 输出：每 epoch 保存 val_macro_f1、val_accuracy、per-class_f1、confusion matrix、lr。
```

## 验证、评测与风险控制

**7）验证与评测流程**

本地验证的最高原则只有一条：**一切以官方 `backend/scoring.py` 和官方模板为准**。README 已经明确写出后端就是用 `backend/scoring.py` 计算 Macro-F1 与 Accuracy，还强调列顺序、缺失值、额外列或文件名不匹配会导致评测失败。所以你的验证脚本不要自己“猜一个差不多”；最稳妥的做法是把官方 scoring 封成一个 Python wrapper，在每个 fold 结束后把预测写成与模板完全同构的临时 CSV，再直接跑官方脚本。fileciteturn0file0

划分策略上，如果文件名或目录里存在明显的 route / trip / video / timestamp 线索，请一定做 **GroupKFold**；若没有这些线索，就在图像级别做 5-fold，并用“每张图 rare-class cell 占比”做近似分层。尤其是当你采用 **cell classifier** 路线时，必须先按图分 fold，再在各自 fold 内展开 700 个 cell 样本，否则会出现同一张图的不同格子同时出现在训练与验证里的严重泄露。对这类路面场景，这是最容易犯、也是最致命的错误之一。fileciteturn0file0

为了让线上榜单不把你带偏，我建议维护三套验证输出：  
第一套是 **OOF Macro-F1 / Accuracy**；  
第二套是 **per-class F1** 与混淆矩阵；  
第三套是 **bootstrap 置信区间**。  
SciPy 官方提供了 bootstrap 置信区间工具，可以很方便地对 OOF 指标做 95% CI；有了这个区间，你就能知道“+0.15 Macro-F1”到底是稳提升，还是噪声震荡。citeturn24search2turn24search13

下面给你一个推荐的训练—验证—提交—部署流程图。它的核心思想是：**先把评分对齐，再做模型升级；先把 OOF 做稳，再碰线上提交。** fileciteturn0file0

```mermaid
flowchart LR
    A[读取规则页与README] --> B[扫描数据与标签格式]
    B --> C[建立图像级5-fold划分]
    C --> D[训练基线 ConvNeXtV2 Grid Head]
    C --> E[训练增强线 SegFormer / Swin / DINOv2]
    D --> F[按模板写临时CSV]
    E --> F
    F --> G[调用官方 scoring.py 本地评测]
    G --> H[OOF误差分析与类别统计]
    H --> I[调整采样/损失/增强/分辨率]
    I --> J[多折多模型集成]
    J --> K[生成最终 submission.csv]
    K --> L[导出 ONNX / TensorRT 部署版本]
```

**9）可能的陷阱、风险与缓解措施**

最大的风险不是模型不够新，而是**评测没对齐**。如果你本地 Accuracy 算成了 subset accuracy，或者自己重建 submission header 时把列顺序写错，线上分数会和你本地完全脱节。缓解方法很直接：**永远从官方模板读入，再覆盖标签列；永远优先调用官方 scoring.py。** fileciteturn0file0 citeturn29search1

第二类风险是**数据泄露**。路面图像经常来自连续采集，邻近帧极其相似；即便 README 没明说视频序列，你也要警惕目录名、拍摄批次、文件名前缀等隐式 group 信息。如果存在，就用 GroupKFold；如果不存在，也要在误差分析里检查“验证集是否含有与训练集几乎同构的图”。这类泄露会让你 OOF 漂亮、线上崩盘。fileciteturn0file0

第三类风险是**对 Public LB 过拟合**。README 表示 Test A 用于初赛实时榜，而 Test B 用于后续榜单，这意味着线上反馈只覆盖一部分测试数据。若你围着 A 榜疯狂调阈值、调后处理、调权重，几乎必然损害 B 榜泛化。缓解办法是把线上的每次改动都约束为：“它必须先在 OOF 上成立，并且 bootstrap CI 不交叉太多”。fileciteturn0file0 citeturn24search2

第四类风险是**标签噪声与弱标注误差**。如果标签文件只是粗网格标注而不是像素级 mask，那么边界区域天然有噪声；这正是我不建议首发就上特别重的 instance segmentation 的原因。缓解办法是使用更鲁棒的 loss 组合、做 per-class 误差分析，以及尝试全图网格头与弱监督分割头双线并行，看哪条线对噪声更不敏感。fileciteturn0file0 citeturn13search1turn14search3

第五类风险是**合规问题**。因为 rules 页正文目前没有被完整解析，所以“外部数据、伪标签、测试集自训练、公开预训练权重、是否允许大规模集成”等条款都不能靠猜。我的建议是默认遵守**最保守策略**：只用官方数据 + 公共预训练权重，不对 Test A/B 做伪标签回灌，直到你亲自二次核对规则页正文为止。citeturn0view0turn5view0

## 推理优化、部署与资源估算

**8）推理优化与部署**

如果你的目标只是竞赛提交，最实用的推理方案是：**PyTorch 原生推理 + batch 读图 + 模板回填 writer**。只有当你需要更低延迟、批量部署或复现场景服务时，再做 ONNX / TensorRT 导出。entity["organization","NVIDIA","gpu company"] TensorRT 官方文档把它定位为面向 NVIDIA GPU 的低延迟、高吞吐推理生态；entity["company","Microsoft","software company"] ONNX Runtime 文档则把它定义为跨平台模型加速器，并给出了 INT8 量化指南。citeturn10search3turn10search1turn10search2turn9search7turn9search3

竞赛里你应当优先做两种推理优化：

第一，**结构优化**：尽量让输出天然是 `20×35×4`，减少后处理逻辑。  
第二，**数值优化**：优先尝试 FP16 / BF16；如果精度掉得很小，再考虑 ONNX INT8。  

ONNX Runtime 文档说明量化本质是 8-bit 线性量化；TensorRT 文档则强调要用 profiling/best practices 来平衡延迟与吞吐。对这道题，INT8 是否值得做，取决于你是否要部署到在线服务；如果只是离线生成 CSV，FP16 通常已经足够。citeturn9search3turn10search2turn10search15

测试时增强建议非常克制。由于任务输出是固定网格，我只建议保留**水平翻转 TTA** 与**少量尺度 TTA**；如果你发现 TTA 给 OOF 带来的收益小于 0.1–0.2 Macro-F1，而推理时长翻倍，那它未必值得。真正更划算的通常是**多 fold soft-vote**，因为它不会改变单模型的几何假设，只是在概率层面平滑方差。fileciteturn0file0

推理 writer 也值得单独强调：README 提到“文件名不匹配会评测失败”，这通常意味着模板里除了 700 个标签列，大概率还有图像标识列或样本顺序约束。最安全的做法不是自己创建一个全新 CSV，而是**读取官方模板，保留全部原列和原顺序，只覆盖标签列**。这会比你手写 header 稳得多。fileciteturn0file0

一个很实用的导出/推理提示词是：

```text
实现一个 submission writer：
- 读取官方 template csv
- 校验样本行数、文件名列、700 个标签列顺序
- 将模型输出的 [N,20,35] 或 [N,700] 预测写回模板
- 保存前检查取值必须在 0..3
- 提供 onnx export 与 onnxruntime inference 脚本
- 保证最终 csv 与模板列名完全一致
```

**11）计算资源估算与成本估算**

下面给的是**工程粗估**，不是精确 benchmark，因为 README 没公布原图分辨率、通道与标签文件实际复杂度。价格方面，我按来自 entity["company","Lambda","ai cloud provider"] 与 entity["company","Runpod","gpu cloud provider"] 官方页面的公开小时价做近似：Lambda A100 40GB 约 \$1.99/h、A100 80GB 约 \$2.79/h、H100 SXM 80GB 约 \$3.99/h；Runpod A100 SXM 约 \$1.79/h、H100 SXM 起价约 \$2.99/h。作为更贵的 hyperscaler 参考，entity["company","Amazon Web Services","cloud provider"] 单卡 H100 级实例常明显更高。以下均**不含存储、出网和空闲等待成本**。citeturn16search0turn16search1turn16search5turn16search15

| 路线 | 推荐 GPU | 显存建议 | 单 fold 时间估计 | 单 fold 粗略成本 |
|---|---|---:|---:|---:|
| ConvNeXtV2-Tiny / Swin-T 网格头 | RTX 4090 / A100 40GB | 24–40GB | 4–8 小时 | \$8–\$22 |
| SegFormer-B2 | A100 40/80GB | 24–40GB | 6–12 小时 | \$12–\$34 |
| SegFormer-B5 / Swin-S | A100 80GB / H100 | 40–80GB | 10–20 小时 | \$28–\$80 |
| DINOv2-B 半冻结 | A100 80GB / H100 | 40–80GB | 8–16 小时 | \$22–\$64 |
| DINOv2-L / Mask2Former 中大版 | 1–2× A100 80GB 或 H100 | 80GB+ | 12–36 小时 | \$34–\$140+ |

如果你做的是**5-fold × 3 模型**的主流冲榜组合，预算现实上会落在“几十到几百美元”区间，取决于你是否使用 A100 40GB、A100 80GB、H100，以及是否进行大规模 TTA。我的经验建议是：**先把单模型 OOF 跑到可信，再开多折和集成**；否则大部分钱会花在盲目试错上。citeturn16search0turn16search1turn16search5

另外，已有论文/报告指出 SegFormer-B5 这类大分割模型在训练时可以逼近 32GB 级显存边界，因此这也是我推荐你优先从 B0/B2 开始，而不是上来就冲 B5 的原因。citeturn20search22turn20search6

## Vibe Coding 提示词与落地清单

**10）可直接复制的实现提示词、结构模板、命令与可视化方案**

先给你一个我认为最有用的**总控提示词**。它可以直接喂给代码助手，让它按竞赛工程思路生成项目，而不是写一个散乱 notebook：

```text
你现在是资深 CV 竞赛工程师。请用 Python 3.11、PyTorch、Lightning、timm、Albumentations 为一个固定 35x20 网格四分类比赛实现完整工程。
要求：
1. 支持从 train/ 读取图像与“对应标签文件”，标签文件格式先做 parser factory，兼容 csv/json/txt/npy。
2. 输出严格对齐 20x35 网格，并可写成 row1_col1 到 row20_col35 的 submission csv。
3. 提供两条模型线：A) ConvNeXtV2/Swin 网格头；B) SegFormer 弱监督分割头。
4. 支持 5-fold、OOF、AMP、DDP、ModelCheckpoint、EarlyStopping、TensorBoard/W&B Logger。
5. 本地评测优先调用 backend/scoring.py；若该脚本不可用，再退化到 flatten 后的 macro f1 和 accuracy。
6. 提供 train / validate / infer / ensemble / export_onnx 命令。
7. 所有配置写到 yaml，所有随机种子可复现，所有路径可从 CLI 覆盖。
```

建议的项目结构如下：

```text
project/
├─ configs/
│  ├─ data.yaml
│  ├─ train_grid_convnextv2.yaml
│  ├─ train_grid_swin.yaml
│  ├─ train_segformer.yaml
│  ├─ hpo.yaml
│  └─ infer.yaml
├─ src/
│  ├─ data/
│  │  ├─ dataset.py
│  │  ├─ parsers.py
│  │  ├─ transforms.py
│  │  └─ splitters.py
│  ├─ models/
│  │  ├─ backbones.py
│  │  ├─ grid_head.py
│  │  ├─ seg_pool_head.py
│  │  └─ factory.py
│  ├─ losses/
│  │  ├─ focal.py
│  │  ├─ soft_f1.py
│  │  └─ ordinal.py
│  ├─ metrics/
│  │  ├─ competition.py
│  │  └─ confusion.py
│  ├─ pipelines/
│  │  ├─ train_module.py
│  │  ├─ infer.py
│  │  ├─ ensemble.py
│  │  └─ export_onnx.py
│  ├─ utils/
│  │  ├─ submission.py
│  │  ├─ checkpointing.py
│  │  └─ seed.py
│  └─ cli.py
├─ scripts/
│  ├─ scan_dataset.py
│  ├─ make_folds.py
│  └─ run_oof.sh
├─ tests/
│  ├─ test_submission_format.py
│  ├─ test_metric_alignment.py
│  └─ test_label_parser.py
└─ notebooks/
   └─ eda.ipynb
```

关键代码片段模板，我建议至少先让代码助手生成这两个：**网格头**与**模板写回器**。

```python
# src/models/grid_head.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class GridClassifier(nn.Module):
    def __init__(self, backbone_name="convnextv2_tiny", num_classes=4, out_grid=(20, 35)):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True,
            out_indices=(1, 2, 3),
        )
        feats = self.backbone.feature_info.channels()[-1]
        self.neck = nn.Sequential(
            nn.Conv2d(feats, feats // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(feats // 2, feats // 4, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(feats // 4, num_classes, kernel_size=1)
        self.out_grid = out_grid

    def forward(self, x):
        feats = self.backbone(x)[-1]      # [B, C, H, W]
        feats = self.neck(feats)
        logits = self.classifier(feats)   # [B, 4, h, w]
        logits = F.adaptive_avg_pool2d(logits, self.out_grid)  # [B, 4, 20, 35]
        return logits
```

```python
# src/utils/submission.py
import numpy as np
import pandas as pd

LABEL_COLS = [f"row{i}_col{j}" for i in range(1, 21) for j in range(1, 36)]

def write_submission(template_csv, preds_20x35, out_csv):
    df = pd.read_csv(template_csv)
    preds = np.asarray(preds_20x35)
    assert preds.ndim == 3 and preds.shape[1:] == (20, 35)
    flat = preds.reshape(preds.shape[0], -1)
    assert flat.shape[1] == 700
    assert set(np.unique(flat)).issubset({0, 1, 2, 3})
    for idx, col in enumerate(LABEL_COLS):
        df[col] = flat[:, idx]
    df.to_csv(out_csv, index=False)
```

训练/验证/推理命令建议统一成以下风格：

```bash
python -m src.cli scan-data --data-root ./data
python -m src.cli make-folds --data-root ./data --n-folds 5
python -m src.cli train --config configs/train_grid_convnextv2.yaml --fold 0
python -m src.cli train --config configs/train_segformer.yaml --fold 0
python -m src.cli validate --config configs/train_grid_convnextv2.yaml --fold 0
python -m src.cli infer --config configs/infer.yaml --ckpt path/to.ckpt --split testA
python -m src.cli ensemble --pred-dir ./oof_preds --strategy weighted_soft_vote
python -m src.cli export-onnx --ckpt path/to.ckpt --out model.onnx
```

超参搜索空间建议集中搜这些，而不是一开始什么都搜：

| 组别 | 重点变量 |
|---|---|
| 学习策略 | lr、wd、warmup、layer decay |
| 模型容量 | backbone variant、drop path、neck width |
| 输入策略 | input size、letterbox vs direct resize、tile size |
| 损失函数 | class weights、focal gamma、label smoothing、ordinal 开关 |
| 数据策略 | rare-class sampler、增强强度、是否 grid mask |
| 集成策略 | folds 数、backbone 组合、TTA 开关、投票权重 |

日志与可视化一定至少记录五类内容：  
一是 `train_loss / val_loss / val_macro_f1 / val_accuracy`；  
二是 `per-class_f1`；  
三是混淆矩阵；  
四是 learning rate 曲线；  
五是“图像 + 20×35 预测热图/错格可视化”。TensorBoard 与 W&B 都支持这些能力，Lightning 也有现成 logger。citeturn23search3turn23search2turn23search36turn23search19

再给你几条更细粒度的局部提示词，适合你分模块调用代码助手：

**数据解析提示词**

```text
读取 train/ 下 2000 张图像与对应标签文件。标签文件格式未知，请实现 parser factory：
- 自动识别 csv/json/txt/npy
- 返回统一的 np.ndarray shape=(20,35)
- 若源标签是 700 列平铺，按 row-major 重排回 20x35
- 若解析失败，打印具体文件和字段异常
- 提供 scan_dataset.py 输出尺寸分布、通道数、标签频次、缺失文件报告
```

**ConvNeXt V2 基线提示词**

```text
实现 ConvNeXtV2-Tiny 网格头基线：
- timm backbone features_only=True
- neck: 轻量 FPN 或两层 conv
- output: [B,4,20,35]
- loss: weighted CE + focal
- metrics: flatten 后 macro_f1 / accuracy
- trainer: Lightning + AMP + checkpoint + early stopping
```

**SegFormer 进阶提示词**

```text
实现 SegFormer-B2 弱监督分割方案：
- 把每个 cell 标签扩成 coarse mask
- 训练时支持 image 和 mask 同步增广
- 输出 dense logits 后再 pool 到 20x35
- 对比 direct mask loss 与 pooled logits loss
- 保存 OOF dense predictions 便于误差分析
```

**DINOv2 迁移提示词**

```text
实现 DINOv2-B grid head 迁移学习：
- 前 5 epoch 冻结 backbone
- head lr=1e-3, backbone lr=1e-5
- 支持最后 N 个 block 解冻
- 导出 CLS feature、patch feature、20x35 pooled feature
- 方便后续做 stacking/distillation
```

**验证对齐提示词**

```text
实现一个 competition metric wrapper：
- 优先调用 backend/scoring.py
- 若不可用，则把所有图像预测与标签展平成一维
- 用 sklearn 计算 macro_f1 和 accuracy
- 明确禁止对 [N,700] 直接调用 accuracy_score 造成 subset accuracy 偏差
- 为每个 fold 输出 per-class f1、confusion matrix、bootstrap CI
```

**推理与提交流程提示词**

```text
实现 infer.py：
- 读取官方 template csv
- 保留原有样本顺序与文件名列
- 将模型输出写回 700 个标签列
- 保存前做类型、空值、列名、取值范围检查
- 支持 TTA、multi-ckpt ensemble、testA/testB 一键切换
```

**故障排查提示词**

```text
帮我检查为什么本地 val_macro_f1 很高但线上很低：
- 对比 header、列顺序、文件名列、行数
- 对比 flatten accuracy 与 subset accuracy
- 对比 fold 划分是否有图像级泄露
- 对比 OOF 与 public LB 调权是否过拟合
- 输出最可能的三个根因及修复补丁
```

**12）参考优先级来源列表**

这道题最合理的资料使用顺序，应当是下面这个优先级：

1. **官方规则页**：所有合规性问题、提交流程、是否允许外部数据与伪标签、最终排行榜解释，全部以 rules 页为最终裁决。当前环境只能确认其为官方规则入口，正文未完整展开，所以这一步你在正式开训前必须亲自复核。citeturn0view0turn5view0  
2. **你上传的 README、官方模板、`backend/scoring.py`**：这是当前最可落地的工程依据，尤其是 35×20、700 列、row-major 顺序、Test A/B 数量、Macro-F1 主指标与格式约束。fileciteturn0file0  
3. **原始论文与官方实现**：ConvNeXt V2、Swin、SegFormer、DINOv2、U-Net、DeepLabV3+、Mask2Former、CORN/CORAL。凡涉及架构优缺点、参数范围、预训练可用性与是否适合 dense prediction，应优先看论文与官方 repo。citeturn17search30turn18search3turn20search4turn22view0turn14search2turn14search3turn13search2turn26search0turn26search1  
4. **框架官方文档**：PyTorch / Lightning / timm / Transformers / MMSegmentation / Detectron2 / ONNX Runtime / TensorRT / TensorBoard / W&B。凡涉及版本、API、分布式、AMP、导出、日志，优先看官方文档。citeturn7search3turn25search12turn25search5turn25search6turn15search1turn11search16turn23search0turn23search1turn9search7turn10search3turn23search3turn23search2  
5. **中文资源**：优先用来加快理解和排查坑，但**不能替代官方规则页、原始论文与官方文档**。如果中文资料与官方规则冲突，一律以官方为准。citeturn0view0turn5view0

综合来看，这场比赛最值得投入的不是“再找一个更花哨的大模型”，而是把**固定网格输出、评测对齐、类不平衡处理、图像级划分、防模板写错**这几件事做扎实。若只给我一句最终建议，那就是：**先用 ConvNeXtV2-Tiny 全图网格头把 OOF 做稳，再用 SegFormer-B2 和 Swin-T 做多样性集成；若 0–3 是等级标签，再补一条 CORN 分支。** 这条路线最符合你当前已知规则，也最适合直接交给 vibe coding 去落地。fileciteturn0file0 citeturn27search2turn20search9turn11search15turn26search0