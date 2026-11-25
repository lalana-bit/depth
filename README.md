# 稀疏Z深度采样与PriorDA重建

唯一主线：**RGB → DA V2相对逆深度 → 选择测距位置 → 获取N个米制Z测量 → 完整PriorDA重建**。使用已有预训练模型，不训练网络。DA指导选位置；稀疏深度的数值来自传感器，当前仿真实验从Z深度GT取值。

**四项对照已完成：292张图、7,008组评估全部核验通过，[结果报告与对比图](results/main/report.md)。**

## 四种固定采样

| 方法 | 选点方式 |
|---|---|
| 全图随机 | 从整张图的有效像素中无放回随机取N点，允许局部集中 |
| 分区随机 | 先分成N个区域，再每区取一个有效点；空区从其余有效像素回补 |
| 仅位置聚类 | 只用像素位置聚类，α=0 |
| 位置＋深度聚类 | 用位置和DA预测远近共同聚类，固定α=1 |

点数为20／50／100。全图随机与分区随机都跑42、43、44三个种子；聚类固定种子。所有方法都使用相同RGB、DA先验和完整PriorDA。α只影响选点，测量值和网络权重不变。

70%覆盖方案与按点数查权重表已退出当前对照。当前不做权重搜索，也不自动切换α；将来确定实际预算后可另做针对性试验。

## 数据与Z深度

共302对RGB–GT、82个场景/环境组：Hypersim220对、VKITTI46对、TartanAir36对。新增232对采用少量分散视角，按场景归组统计。当前评价原有60张和新增232张，共292张；原开发集10张保留作后续开发，不再用于当前选参。

- 原70对：`data/`；新增232对：`E:/sth_interesting/depth_extra/data/`。
- Hypersim原始HDF5是径向距离，全部220张已用官网每场景射线矩阵转换为米制Z，独立保存在E盘`depth_extra/z_depth/`，原始文件未覆盖。
- VKITTI PNG乘0.01得到米；TartanAir NPY按米读取，≥1000米远背景不参与评价。
- 统一使用[scripts/z_data.py](scripts/z_data.py)，配置为[data/z_depth.json](data/z_depth.json)。
- [几何定义、转换与核验](docs/depth_geometry_review.md) · [转换前后图](results/depth_geometry/conversion_comparison.png)

## 运行

```powershell
# 当前四项；已有当前结果时核对后恢复，不重复运行网络
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/run.py all

# 核验全部输入/输出与指标，生成报告和对比图
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/report.py

& E:/pytorch_CUDA/Scripts/python.exe -B -m unittest discover -s tests -v
```

输出直接保存为无损压缩float32 NPZ，不再需要单独压缩步骤。代码、权重、清单和来源记录通过哈希冻结；同一协议下可恢复进度。

## 结果与评价

工作区只保留`results/main/`主实验与`results/depth_geometry/`几何核验。大型先验、测距与原始预测存于`E:/sth_interesting/depth_extra/reconstruction_z/`，每图一个NPZ。

本次复用三种保留方法的4,380组已核验Z输入与预测，只对新增全图随机补跑2,628次网络推理。退出方法已从当前评价结果包中移除，四项共同评价区域与7,008组指标已重算，复算差异为0；来源见[source.json](results/main/source.json)。旧开发记录保留作追溯，不再参与当前运行。

每帧排除当前全部方法、种子和三个预算的采样点并集，在共同未测的有效像素上评分。先平均种子与同场景图片，再按场景等权；原有与新增场景、不同数据集分别报告。指标包含AbsRel、RMSE、MAE、δ1与边界误差，置信区间按场景配对计算。

预测不回填GT。GT有效性用于候选区域，属于理想有效回波仿真；未选中的GT数值只用于评分。数据已用于探索，预训练也可能有数据集重叠，不能称为全新盲测。少量测量能配合RGB和DA先验产生细节，不能解释为仅靠这些测量点恢复所有细节。

目录：`scripts/`主线代码，`tests/`必要测试，`models/`官方代码与两份必要权重，`data/`原数据与标定，`docs/`说明与[清理记录](docs/cleanup.md)。
