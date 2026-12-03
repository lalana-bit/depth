# PriorDA 稀疏深度重建与 DPT LoRA 微调

流程为 **RGB → DA V2 Small 相对逆深度 → 位置＋深度聚类选点 → 读取测点的米制 Z → PriorDA ViT-S 重建**。仿真中按选定坐标读取 Z 深度真值，实测时由测距传感器提供测点值。

## 按相对深度选点

1. 从有效候选像素中随机抽取最多 5,000 个。仿真使用深度有效掩码，模拟可获得测量的像素。
2. 将横、纵坐标分别归一化到 $[0,1]$。对整张图的有效像素取 DA V2 相对逆深度的第 1、99 百分位，再线性归一化并截断到 $[0,1]$。
3. 在 $(x,y,p)$ 上做 K-means，其中 $p$ 为归一化后的相对逆深度。距离为 $\Delta x^2+\Delta y^2+\Delta p^2$。初始化三次，每次迭代 30 轮，选簇内平方距离最小的一次。空间上靠得很近但远近差异明显的两点，因第三个坐标不同，有机会落在不同簇中。
4. 每簇取离质心最近的实际像素。若出现空簇，就从剩余候选中优先选离已有测点最远的点，补足测点预算。

相对逆深度用于确定位置，送入 PriorDA 的测量值来自所选像素的米制 Z。[选点实现](scripts/sampling.py)

## 微调配置

| 项目 | 默认配置 |
|---|---|
| 底座 | 官方 PriorDA ViT-S v1.0，冻结 ViT-S 编码器、DA V2 和原卷积参数 |
| LoRA | 覆盖 DPT 内 32 个卷积，含两个转置卷积。秩上限 64，可训练参数 1,520,161 |
| 训练 | FP32，默认 `--batch-size 1`，AdamW，学习率 0.0001。训练图打乱后，交替使用 20 或 50 个测点 |
| 损失 | 对有效未测像素的 $\log(1+Z)$ 计算 Smooth L1 |
| 验证 | 用同一批图和坐标比较微调前后 20、50、100 点。各预算共同排除三套测点的并集，按场景等权汇总 |
| 检查点 | 默认每处理 500 张输入图后，在首个批次结束时保存适配器和优化器状态。按 20 点验证集的 AbsRel 最低值保存最佳适配器 |

每层将卷积核按实际存储形状展开，用 $W+BA$ 做卷积。秩取 64 与矩阵两维中的最小值，残差初始为零。可用 `--mode full` 直接更新整个 DPT 的 2,654,657 个原有参数，作为同协议对照。[LoRA 实现](scripts/dpt_lora.py) · [训练入口](scripts/train_priorda_lora.py)

## Hypersim 数据与深度定义

`E:/sth_interesting/hypersim_train` 保存官方公开训练拆分的 59,543 对 RGB 与 Z 深度。完整验收后，默认划出 18 个场景验证，每场景取 6 帧，共 108 帧，训练使用其余 347 个场景的 56,336 帧。验证场景剩余的帧也从训练中排除。真实 RGB 与对齐深度的泛化评估另行进行。[下载与验收](docs/hypersim_full_train.md)

Hypersim 原始 `depth_meters` 是光心到物体的直线距离 $r$。对每个像素，用场景相机矩阵求射线 $q$，取其单位向量沿前向光轴的分量，得到 $Z=r(-q_z)/\lVert q\rVert$。两者都以米为单位。下载程序在原分辨率转换再保存，HDF5 记录光轴深度与单位。[转换过程](docs/depth_geometry_review.md)

## 微调模型与指标

20/50 点混合训练的第 1–5 轮集中在 [results/training/lora_r64_mixed/](results/training/lora_r64_mixed/)。第一轮使用 batch size 1，第二轮中途改为 8，后续沿用 8。

| 路径 | 内容 |
|---|---|
| `last.pth` | 主线最新断点，当前为第五轮结束。包含 LoRA 权重、AdamW 状态和训练进度，可接着训练 |
| `best.pth` | 按 20 点 AbsRel 选出的最佳微调权重，当前来自第二轮（5.940%）。用于推理和评估时加载到同一个 PriorDA 底座 |
| `epochs/01/` 至 `epochs/05/` | 各轮结束时的 `last.pth`、当时的 `best.pth` 和训练配置。比较每轮最终权重时，读取对应的 `last.pth` 中的 `weights` |
| [history.csv](results/training/lora_r64_mixed/history.csv) | 第 0–5 轮在 20、50、100 点下的汇总指标。第 0 轮为未微调基线，`loss` 是当轮的平均训练损失 |
| `val_000.csv` 至 `val_005.csv` | 同一验证集的逐图记录，每个文件含 108 张图在三个点数下的结果。`val_000.csv` 对应未微调基线 |
| [epochs/01/eval_216/](results/training/lora_r64_mixed/epochs/01/eval_216/) | 在同一批 216 张图上比较未微调基线与混合训练首轮的指标 |

主目录的 `training_setup.json` 记录续训配置。继续在主目录训练时，脚本会更新 `last.pth` 和 `history.csv`，并新增对应轮次的 `val_*.csv`。如果还要单独留存后续某一轮的模型，可在该轮验证完成后，把当时的 `last.pth`、`best.pth` 和 `training_setup.json` 复制到 `epochs/` 下相应编号的目录。

## 运行与续训

在仓库根目录使用现有 CUDA 环境。

```powershell
# 用一张已下载的图检查前向、梯度和更新，在内存中跑一步
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/train_priorda_lora.py --smoke

# 检查完整数据验收状态和场景划分
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/train_priorda_lora.py --check-data

# 从头开始独立实验，默认 rank 上限为 64
& E:/pytorch_CUDA/Scripts/python.exe -u -B scripts/train_priorda_lora.py --epochs 1 --output results/training/lora_r64_new

# 如需继续第六轮，从合并后的主目录自动读取最新断点
& E:/pytorch_CUDA/Scripts/python.exe -u -B scripts/train_priorda_lora.py `
  --epochs 6 --batch-size 8 --checkpoint-every 500 `
  --output results/training/lora_r64_mixed
```

`--epochs` 是包含已完成轮次在内的总轮数。沿用当前配置时，用相同的 `--output` 即可从最近保存的位置继续。要从某个历史轮次开独立实验，或调整 batch size，使用 `--resume-from` 指向对应目录下的 `last.pth`，并给 `--output` 指定新目录。每张图独立选点和粗对齐，PriorDA 在精细重建时将同尺寸图合批计算，训练损失按图等权平均。

若进程异常退出并残留空目录 `.training.lock`，确认同一输出目录无训练进程后可删除该空目录再续跑。
