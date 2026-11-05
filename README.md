# 稀疏绝对深度采样与重建

**先看 [主要对比项与重建图索引](COMPARISON.md)**：八项方法的输入、重建策略、每项单独与 GT 的对比图，以及全部场景的同屏重建和误差图。

- [完整实验报告与本周汇报](WEEKLY_REPORT.md)
- [八项重建的 500 点指标](results/recon/baseline500.png)
- [均匀网格 vs 随机：完整 PriorDA](results/grid_random/report.md)
- [四种选点：覆盖与最近邻补全](results/sampling/report.md)
- [压缩感知相关论文与本地 PDF](references/cs/README.md)

## 当前保留的三类对比

| 对比 | 固定条件 | 改变什么 | 结果目录 |
|---|---|---|---|
| 八项重建 | 同一随机测距，100/500/2000 点 | 插值、单目全局/局部/加权、官方 PriorDA 粗/完整、经典 CS、PriorDA＋CS | results/recon |
| 网格与随机 | 同一个完整 PriorDA | 测距位置；在双方共同未测像素评分 | results/grid_random |
| 四种选点 | 相同点数、最近邻补全 | 均匀、随机、分区随机、分区随机＋RGB 边缘 | results/sampling |

八项重建共 1680 条评估，网格与随机另有 420 条。正式比较使用全部 70 帧；预览选择每个场景的第一帧。每项方法的单独图固定使用室内 ai_003_001/0000、室外 Scene20/00000 的 500 点输入。

当前完整 PriorDA 仍是最好模型基线；DCT 压缩感知误差修正未带来整体提升。网格对完整模型也并非普遍优于随机。详细数值、负结果和结论范围均保留。

## 目录

```text
data/                  70 对原始 RGB、绝对深度、配对表和预览
models/                官方权重、源代码、来源记录及固定 DA V2 先验
results/
  samples/             840 份米制稀疏深度，不改采样位置
  sampling/            四种选点的指标和点位图
  recon/               八项重建的统一结果
    plots/             24 组八项同屏重建＋误差图，共 48 张
    methods/           每种方法的室内/室外单独对照，共 16 张
    examples/          24 份代表帧原分辨率数组
    reference.csv      原六项指标，用于回归核验
    inputs.csv         全部随机输入及原始模型输出哈希
  grid_random/         网格与随机的配对结果、24 张对照图
  integrity.json       整理前的数据与指标完整性记录
  audit.json           当前统一核验结果
scripts/               数据准备、采样、重建、图片与报告、统一核验
references/cs/         四篇原始论文、本地 PDF、阅读说明和来源哈希
docs/history/          原有 PPT 和汇报稿，保留作历史记录
tests/                 当前采样、校准、官方适配和 CS 测试
.deps/                 本工作区实际使用的依赖
```

已删除退出主线的 TV、自训轻量网络、手写稳定化分支、重复四项/六项结果、废弃入口与中间进度文件。大体积网络输出缓存已清理，哈希清单与代表原始数组保留；重跑可自动重新推理，默认不保留整批缓存。清理记录见 [docs/cleanup.md](docs/cleanup.md)。

## 数据和公平性

| 数据集 | 场景 / 帧数 | GT 定义 |
|---|---|---|
| Hypersim | 5 / 40 | HDF5 `dataset`，到相机光心的欧氏距离，单位米 |
| Virtual KITTI 2 | 3 / 30 | 16 位 PNG，相机 Z 深度，原值×0.01 为米 |

GT 不归一化，两种深度定义分别统计。VKITTI 的 65535 远裁剪值排除，预览黑区是无效区域的显示遮罩。[查看 8 场景总览](data/scenes.jpg)。

所有网络冻结。现有比较共用 DA V2 Small 先验和官方 PriorDA v1.1 ViT-B 精修，尚未切换默认 Base。随机输入固定种子 42；均匀为恰好 N 个小格的中心附近有效点，空格按已记录规则补点。采样来自已知 GT 有效区域，是合成数据实验协议。

## 运行

在根目录执行，现有数据、权重和固定参数已经齐备：

```powershell
# 重建实验；自动生成缺失的网络输出，默认不留下整批缓存
& 'E:/pytorch_CUDA/Scripts/python.exe' scripts/reconstruct.py
# 八项图片、图表、COMPARISON 和周报
python scripts/report.py
# 网格与随机的完整模型对比
& 'E:/pytorch_CUDA/Scripts/python.exe' scripts/compare_sampling.py
python scripts/sampling_report.py
# 统一核验
python scripts/audit.py
& 'E:/pytorch_CUDA/Scripts/python.exe' -m unittest discover -s tests
```

重建四种稀疏采样及统计：`python scripts/sample.py`。重建数据索引与预览：`prepare.py`、`preview.py`；缺文件时使用 `download.py`。首次模型准备为 `setup_pretrained.py`、`setup_priorda.py`，单目先验为 `cache_mono.py`。这些程序均在 scripts 下。

重建参数已固定；只有需要重新开发选参时才使用 `reconstruct.py --pilot`。预算检查已合并为 `reconstruct.py --convergence`。需要保留原始网络输出时使用 `--keep-cache`；更新报告不必重跑推理。

依赖见 requirements.txt；CUDA 求解复用 E:/pytorch_CUDA，CuPy 与 CUDA 头文件放在本地 .deps，未修改用户的 CUDA 环境。源代码、权重许可与来源保留在 models 中。

## Git 管理范围

版本管理保留代码、文档、指标、来源记录和对比图。下载的数据、模型权重、本地依赖、数值数组和论文 PDF 由 .gitignore 排除，仍保存在本机。换到新目录后需要按上述准备流程恢复这些文件。实验记录与官方源文件按原始字节保存，避免换行转换影响哈希核验。
