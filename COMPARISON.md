# 主要对比项与重建图索引

**先区分两类实验：重建方法对比固定随机采样；均匀与随机对比固定完整 PriorDA 模型。** 全部使用绝对米制深度，网络均冻结，不训练新模型。

## 一、随机采样下的八项重建策略

共同设置：70 帧、8 场景、100/500/2000 点。有效像素中无放回随机选点，种子 42；同一帧同一点数，各方法使用完全相同的坐标和值。指标只在未测有效位置计算，场景等权。

| 对比项 | 输入 | 重建策略 | 室内 500 点图 | 室外 500 点图 |
|---|---|---|---|---|
| 线性插值 | 仅稀疏深度 | 测距点形成三角网格，网格内线性插值，范围外取最近测量值。 | [查看](results/recon/methods/linear_hypersim_500.jpg) | [查看](results/recon/methods/linear_vkitti_500.jpg) |
| 单目全局对齐 | DA V2 先验＋稀疏深度 | 用全部测距点，拟合一组全图共用的逆深度尺度和偏移。 | [查看](results/recon/methods/global_hypersim_500.jpg) | [查看](results/recon/methods/global_vkitti_500.jpg) |
| 单目局部对齐 | 同一 DA V2 先验＋稀疏深度 | 每个位置使用最近 5 个点，等权拟合局部逆深度关系。 | [查看](results/recon/methods/local_hypersim_500.jpg) | [查看](results/recon/methods/local_vkitti_500.jpg) |
| 单目局部加权对齐 | 同一 DA V2 先验＋稀疏深度 | 同样使用最近 5 个点，距离越近，拟合中的权重越大。 | [查看](results/recon/methods/weighted_hypersim_500.jpg) | [查看](results/recon/methods/weighted_vkitti_500.jpg) |
| PriorDA 粗重建 | 同一 DA V2 先验＋稀疏深度 | 运行作者提供的第一阶段粗对齐，保留其原始拟合方式。 | [查看](results/recon/methods/priorda_coarse_hypersim_500.jpg) | [查看](results/recon/methods/priorda_coarse_vkitti_500.jpg) |
| PriorDA 完整重建 | RGB＋同一先验＋稀疏深度 | 官方粗结果和相关条件，继续输入现成 ViT-B 精修网络。 | [查看](results/recon/methods/priorda_full_hypersim_500.jpg) | [查看](results/recon/methods/priorda_full_vkitti_500.jpg) |
| 经典压缩感知（DCT） | 仅稀疏深度 | 假设深度在 DCT 中可稀疏表示，使用 PyLops FISTA 恢复系数。 | [查看](results/recon/methods/cs_dct_hypersim_500.jpg) | [查看](results/recon/methods/cs_dct_vkitti_500.jpg) |
| PriorDA＋压缩感知修正 | 完整 PriorDA 原始输出＋同一测距 | 从已测位置计算模型误差，用 DCT 稀疏恢复误差图，再加回模型结果。 | [查看](results/recon/methods/priorda_cs_hypersim_500.jpg) | [查看](results/recon/methods/priorda_cs_vkitti_500.jpg) |

上述单方法图统一从左到右显示：**RGB → 稀疏测距点 → GT → 该方法重建 → 误差**。室内固定 ai_003_001/0000，室外固定 Scene20/00000；两者都是原先指定的代表帧，不按方法表现挑图。

完整模型仍是 DA V2 Small 相对逆深度先验＋PriorDA v1.1 ViT-B 精修。尚未切换官方默认 Base，也没有运行 Marigold-DC；不能把它们列成已完成对比。

### 各项主要回答什么

- **线性插值**（CSV 标识 `linear`）：提供不使用模型先验的参照。
- **单目全局对齐**（CSV 标识 `global`）：检查一组全局换算关系是否够用。
- **单目局部对齐**（CSV 标识 `local`）：检查不同位置分别校准的作用。
- **单目局部加权对齐**（CSV 标识 `weighted`）：检查距离权重的作用；与前两项共用工程数值保护。
- **PriorDA 粗重建**（CSV 标识 `priorda_coarse`）：检查官方粗阶段；不额外加入手写回退或深度限幅。
- **PriorDA 完整重建**（CSV 标识 `priorda_full`）：当前完整模型基线，网络权重冻结。
- **经典压缩感知（DCT）**（CSV 标识 `cs_dct`）：传统压缩感知参考；固定 200 轮，不代表所有 CS 算法。
- **PriorDA＋压缩感知修正**（CSV 标识 `priorda_cs`）：验证 CS 能否改善完整模型；原始模型输出先不覆盖已测值。

线性与 CS 两项只使用测距。全局、局部和加权三项是基础参照，不再作为主要研究优化方向；它们的方差保护、回退和范围裁剪与官方粗阶段不同，不能把差距全部归因于权重。

PriorDA＋CS 的修正输入来自网络覆盖测距点之前的原始结果；它不等于新网络或 Sparse-Gen 的论文复现。本轮未获得整体提升，负结果保留。

### 每个场景、三档点数的八项同屏图

重建图包含 RGB、GT、共同测距点、相对先验及全部八项；误差图将八项放在统一误差色标下。

| 场景 | 100 点 | 500 点 | 2000 点 |
|---|---|---|---|
| ai_001_001 | [重建](results/recon/plots/hypersim_ai_001_001_100_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_001_100_error.jpg) | [重建](results/recon/plots/hypersim_ai_001_001_500_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_001_500_error.jpg) | [重建](results/recon/plots/hypersim_ai_001_001_2000_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_001_2000_error.jpg) |
| ai_001_002 | [重建](results/recon/plots/hypersim_ai_001_002_100_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_002_100_error.jpg) | [重建](results/recon/plots/hypersim_ai_001_002_500_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_002_500_error.jpg) | [重建](results/recon/plots/hypersim_ai_001_002_2000_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_002_2000_error.jpg) |
| ai_001_004 | [重建](results/recon/plots/hypersim_ai_001_004_100_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_004_100_error.jpg) | [重建](results/recon/plots/hypersim_ai_001_004_500_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_004_500_error.jpg) | [重建](results/recon/plots/hypersim_ai_001_004_2000_depth.jpg) / [误差](results/recon/plots/hypersim_ai_001_004_2000_error.jpg) |
| ai_002_001 | [重建](results/recon/plots/hypersim_ai_002_001_100_depth.jpg) / [误差](results/recon/plots/hypersim_ai_002_001_100_error.jpg) | [重建](results/recon/plots/hypersim_ai_002_001_500_depth.jpg) / [误差](results/recon/plots/hypersim_ai_002_001_500_error.jpg) | [重建](results/recon/plots/hypersim_ai_002_001_2000_depth.jpg) / [误差](results/recon/plots/hypersim_ai_002_001_2000_error.jpg) |
| ai_003_001 | [重建](results/recon/plots/hypersim_ai_003_001_100_depth.jpg) / [误差](results/recon/plots/hypersim_ai_003_001_100_error.jpg) | [重建](results/recon/plots/hypersim_ai_003_001_500_depth.jpg) / [误差](results/recon/plots/hypersim_ai_003_001_500_error.jpg) | [重建](results/recon/plots/hypersim_ai_003_001_2000_depth.jpg) / [误差](results/recon/plots/hypersim_ai_003_001_2000_error.jpg) |
| Scene01 | [重建](results/recon/plots/vkitti_Scene01_100_depth.jpg) / [误差](results/recon/plots/vkitti_Scene01_100_error.jpg) | [重建](results/recon/plots/vkitti_Scene01_500_depth.jpg) / [误差](results/recon/plots/vkitti_Scene01_500_error.jpg) | [重建](results/recon/plots/vkitti_Scene01_2000_depth.jpg) / [误差](results/recon/plots/vkitti_Scene01_2000_error.jpg) |
| Scene02 | [重建](results/recon/plots/vkitti_Scene02_100_depth.jpg) / [误差](results/recon/plots/vkitti_Scene02_100_error.jpg) | [重建](results/recon/plots/vkitti_Scene02_500_depth.jpg) / [误差](results/recon/plots/vkitti_Scene02_500_error.jpg) | [重建](results/recon/plots/vkitti_Scene02_2000_depth.jpg) / [误差](results/recon/plots/vkitti_Scene02_2000_error.jpg) |
| Scene20 | [重建](results/recon/plots/vkitti_Scene20_100_depth.jpg) / [误差](results/recon/plots/vkitti_Scene20_100_error.jpg) | [重建](results/recon/plots/vkitti_Scene20_500_depth.jpg) / [误差](results/recon/plots/vkitti_Scene20_500_error.jpg) | [重建](results/recon/plots/vkitti_Scene20_2000_depth.jpg) / [误差](results/recon/plots/vkitti_Scene20_2000_error.jpg) |

[三档点数指标曲线](results/recon/comparison.png) · [500 点八项指标](results/recon/baseline500.png) · [全部数值与原理](results/recon/report.md)

## 二、固定完整 PriorDA：均匀网格 vs 随机

同样 70 帧、三档点数，但模型固定，只改变测距位置。双方都没有测过的相同有效像素才评分，即排除两种测量点的并集。这些分数与上一类实验的评分区域略有差异，不能不加区分地混表。

| 场景 | 100 点 | 500 点 | 2000 点 |
|---|---|---|---|
| ai_001_001 | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_001_100.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_001_500.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_001_2000.jpg) |
| ai_001_002 | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_002_100.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_002_500.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_002_2000.jpg) |
| ai_001_004 | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_004_100.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_004_500.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_001_004_2000.jpg) |
| ai_002_001 | [点位、重建与误差](results/grid_random/plots/hypersim_ai_002_001_100.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_002_001_500.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_002_001_2000.jpg) |
| ai_003_001 | [点位、重建与误差](results/grid_random/plots/hypersim_ai_003_001_100.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_003_001_500.jpg) | [点位、重建与误差](results/grid_random/plots/hypersim_ai_003_001_2000.jpg) |
| Scene01 | [点位、重建与误差](results/grid_random/plots/vkitti_Scene01_100.jpg) | [点位、重建与误差](results/grid_random/plots/vkitti_Scene01_500.jpg) | [点位、重建与误差](results/grid_random/plots/vkitti_Scene01_2000.jpg) |
| Scene02 | [点位、重建与误差](results/grid_random/plots/vkitti_Scene02_100.jpg) | [点位、重建与误差](results/grid_random/plots/vkitti_Scene02_500.jpg) | [点位、重建与误差](results/grid_random/plots/vkitti_Scene02_2000.jpg) |
| Scene20 | [点位、重建与误差](results/grid_random/plots/vkitti_Scene20_100.jpg) | [点位、重建与误差](results/grid_random/plots/vkitti_Scene20_500.jpg) | [点位、重建与误差](results/grid_random/plots/vkitti_Scene20_2000.jpg) |

[均匀与随机的指标图](results/grid_random/comparison.png) · [详细报告](results/grid_random/report.md)

当前结果：网格的 AbsRel 更低为 2/6 组，MAE 更低为 3/6 组。室内三档 AbsRel 随机更低；室外 500/2000 点网格略低。单一种子与少量场景不构成普遍保证。CS 两项尚未与网格交叉测试。

## 三、原四种选点策略

均匀网格、随机、分区随机、分区随机＋RGB 边缘四种选点的覆盖与最近邻补全对比，保留在 [采样报告](results/sampling/report.md)、[指标图](results/sampling/metrics.png)和[点位图](results/sampling/plots)。这里的最近邻排名不能代替完整网络排名。

## 看图时需要知道

- GT 和各重建图使用相同米制色标；相对单目先验单独显示，其数值不是米。彩色图只是预览，没有修改原始深度。
- 黑色区域是无效 GT 或 VKITTI 远裁剪区域的显示遮罩，不表示所有方法都在那里产生空洞。
- 误差统一按室内 0.5 米、室外 20 米达到红色显示；超过显示上限的真实误差仍完整计入 CSV，没有按图像色标裁剪分数。
- Hypersim 是到光心的欧氏距离，VKITTI 是相机 Z 深度，均为米；它们分开统计。
- 全部原分辨率结果有 70 帧指标；同屏图选择每场景第一帧，共 24 组，不代表只评估了展示帧。

原始数据见 [场景总览](data/scenes.jpg)，原理与本周流程见 [WEEKLY_REPORT.md](WEEKLY_REPORT.md)。
