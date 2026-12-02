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

## 运行

在仓库根目录使用现有 CUDA 环境。

```powershell
# 用一张已下载的图检查前向、梯度和更新，在内存中跑一步
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/train_priorda_lora.py --smoke

# 检查完整数据验收状态和场景划分
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/train_priorda_lora.py --check-data

# 数据验收通过后运行，默认 rank 64
& E:/pytorch_CUDA/Scripts/python.exe -u -B scripts/train_priorda_lora.py --epochs 1 --checkpoint-every 100

# 每批最多 4 张图，一次 AdamW 更新
& E:/pytorch_CUDA/Scripts/python.exe -u -B scripts/train_priorda_lora.py --epochs 1 --checkpoint-every 100 --batch-size 4

# 第一轮训练和验证结束后，从 batch 1 的断点接上第二轮
& E:/pytorch_CUDA/Scripts/python.exe -u -B scripts/train_priorda_lora.py --epochs 2 --checkpoint-every 100 --batch-size 4 --resume-from results/training/lora_r64/last.pth

# 运行第四轮。再次执行同一命令时，会从第四轮输出目录的最新检查点接着训练
& E:/pytorch_CUDA/Scripts/python.exe -u -B scripts/train_priorda_lora.py --epochs 4 --checkpoint-every 100 --batch-size 8 --resume-from results/training/lora_r64_mixed_epoch3_b8/last.pth --output results/training/lora_r64_mixed_epoch4_b8
```

默认结果写到 `results/training/lora_r64/`。比如 `--batch-size 4` 会用 `results/training/lora_r64_b4/`。每张图独立选点和粗对齐，PriorDA 精细重建将相同尺寸的图合批计算，训练损失按图等权平均。

`--epochs` 是包括已完成轮次在内的总轮数。沿用原 batch size 时，直接增加 `--epochs` 即可。换 batch size 时，在已保存的检查点退出原进程，用 `--resume-from` 指定来源目录的 `last.pth`，并指定新的 `--batch-size`。轮内续训会继承模型、AdamW 状态、累计损失和验证历史，从下一张未处理的图开始，结果写入新目录。可用 `--output` 指定单独的目录。

`val_000.csv` 是未微调基线，`val_001.csv` 等为各轮逐图指标，`history.csv` 为各预算汇总。`best.pth` 存放最优适配器，使用同一命令自动从 `last.pth` 续跑。若进程异常退出并残留空目录 `.training.lock`，确认同一输出目录无训练进程后可删除该空目录再续跑。
