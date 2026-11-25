# 四种固定采样：Z深度重建对比

**当前仅保留全图随机、分区随机、仅位置聚类、固定α=1的位置＋深度聚类。**

统一链路：RGB → DA V2相对逆深度 → 选测距位置 → 获取N个米制Z测量 → 完整PriorDA。模型冻结，无训练。
全图随机从整张图的有效像素中无放回取N点，不保证每个区域都有点；分区随机先分N区，每区取一点，空区按有效像素回补。两个随机方法都使用42、43、44三个种子。聚类固定种子，α分别为0和1，不随点数改变。

数据共302对、82个场景/环境组。本报告评价原有60张与新增232张，共292张；原开发集10张保留作后续开发，当前不选参。新增数据分别含60个Hypersim场景、12个TartanAir环境、2个VKITTI地点。

本次保留三种方法的4,380组原始Z输入和网络预测，补算全图随机2,628次网络推理，共7,008组。保留数据的联合哈希与删项前完全一致。由于方法集合改变，已按当前四项重算共同评价区域和全部指标。来源见[source.json](source.json)。

## 新增场景指标

AbsRel单位%，越低越好。先平均种子和同场景图片，再按场景等权；不同数据集分开报告。其他指标见[汇总CSV](eval/summary.csv)。

### hypersim

| 采样方法 | 20点 | 50点 | 100点 |
|---|---:|---:|---:|
| 全图随机 | 6.266 | 4.279 | 3.429 |
| 分区随机 | 5.552 | 3.808 | 3.202 |
| 仅位置聚类 | 5.519 | 3.743 | 3.070 |
| 位置＋深度聚类（α=1） | 4.922 | 3.551 | 2.982 |

### tartanair

| 采样方法 | 20点 | 50点 | 100点 |
|---|---:|---:|---:|
| 全图随机 | 15.054 | 10.235 | 9.444 |
| 分区随机 | 11.568 | 9.614 | 8.777 |
| 仅位置聚类 | 10.989 | 9.959 | 8.445 |
| 位置＋深度聚类（α=1） | 10.550 | 9.239 | 8.279 |

### vkitti

| 采样方法 | 20点 | 50点 | 100点 |
|---|---:|---:|---:|
| 全图随机 | 8.496 | 6.522 | 5.826 |
| 分区随机 | 8.991 | 6.067 | 5.388 |
| 仅位置聚类 | 7.456 | 5.755 | 5.134 |
| 位置＋深度聚类（α=1） | 7.875 | 5.909 | 5.158 |

## 结果解释

以下列出各预算最低的平均AbsRel，只代表当前数据。置信区间见[配对统计](confidence.csv)，相对分区随机的变化小于0表示误差降低，区间跨0表示证据不足。VKITTI只有2个新地点，仅作描述。

- hypersim：20点：位置＋深度聚类（α=1）（4.922%）；50点：位置＋深度聚类（α=1）（3.551%）；100点：位置＋深度聚类（α=1）（2.982%）。
- tartanair：20点：位置＋深度聚类（α=1）（10.550%）；50点：位置＋深度聚类（α=1）（9.239%）；100点：位置＋深度聚类（α=1）（8.279%）。
- vkitti：20点：仅位置聚类（7.456%）；50点：仅位置聚类（5.755%）；100点：仅位置聚类（5.134%）。

AbsRel和米制RMSE可能给出不同排序，不能用单一指标认定全面最优。DA预测指导选点和重建；“仅位置聚类”也始终向PriorDA提供完整RGB与DA先验。20个点只代表20个绝对深度测量，图像细节同时来自已有视觉先验。
每帧评价所有当前方法、全部种子和三个预算共同未测的有效像素。GT有效性用于候选区域，属于理想有效回波仿真；GT数值只在选中的N点作为测量，其余仅用于评分。
原有数据已用于探索，预训练也可能有数据集重叠，本次不是全新盲测。执行时间来自实际运行，多进程调度影响seconds，只作记录。

## 对比图与原始结果

- [AbsRel曲线](plots/absrel_pct.png) · [RMSE曲线](plots/rmse_m.png) · [δ1曲线](plots/delta1_pct.png)
- [逐图指标](eval/frames.csv) · [场景均值](eval/scenes.csv) · [审计](audit.json)
- 原始float32预测、点坐标和Z测量：`E:/sth_interesting/depth_extra/reconstruction_z/eval/`。每图一个无损压缩NPZ，只含当前四项。

对比图包含RGB、完整Z GT、DA相对逆深度，以及四种方法各自的稀疏点阵、原始重建与误差。点标记为看清而放大，黑底表示未测；预测没有回填GT。
同帧GT和重建共享米制色标，DA独立使用相对色标。每张对比图中的四种方法共享误差色标，具体上限标于图中；不同点数的显示上限可能不同，显示截断不影响评分。GT无效或远裁剪区域统一遮黑，接近零的误差也呈暗色。

- hypersim / ai_003_006：[20点](plots/hypersim_ai_003_006_20.png) · [50点](plots/hypersim_ai_003_006_50.png) · [100点](plots/hypersim_ai_003_006_100.png)
- hypersim / ai_008_007：[20点](plots/hypersim_ai_008_007_20.png) · [50点](plots/hypersim_ai_008_007_50.png) · [100点](plots/hypersim_ai_008_007_100.png)
- hypersim / ai_013_002：[20点](plots/hypersim_ai_013_002_20.png) · [50点](plots/hypersim_ai_013_002_50.png) · [100点](plots/hypersim_ai_013_002_100.png)
- tartanair / abandonedfactory：[20点](plots/tartanair_abandonedfactory_20.png) · [50点](plots/tartanair_abandonedfactory_50.png) · [100点](plots/tartanair_abandonedfactory_100.png)
- tartanair / hospital：[20点](plots/tartanair_hospital_20.png) · [50点](plots/tartanair_hospital_50.png) · [100点](plots/tartanair_hospital_100.png)
- tartanair / seasonsforest：[20点](plots/tartanair_seasonsforest_20.png) · [50点](plots/tartanair_seasonsforest_50.png) · [100点](plots/tartanair_seasonsforest_100.png)
- vkitti / Scene06：[20点](plots/vkitti_Scene06_20.png) · [50点](plots/vkitti_Scene06_50.png) · [100点](plots/vkitti_Scene06_100.png)
- vkitti / Scene18：[20点](plots/vkitti_Scene18_20.png) · [50点](plots/vkitti_Scene18_50.png) · [100点](plots/vkitti_Scene18_100.png)

当前292份结果包已无损压缩，总计14.89GiB。所有预测与Z测量均通过重新解码、哈希及数值检查。
