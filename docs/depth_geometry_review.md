# Hypersim的Z深度转换

2026-11-17：现有全部220张Hypersim（原40张＋新增180张，共65个场景）已从径向距离转换为**正向光轴Z深度，单位米**。原始数据保留，旧径向推理已删除。当前对比为全图随机、分区随机、仅位置聚类、固定α=1的位置＋深度聚类，见[当前报告](../results/main/report.md)。当前减少方法时沿用了已核验的Z预测，仅补算新增的全图随机，详细来源见[source.json](../results/main/source.json)。

## 为什么需要转换

相机到一个点的直线距离是径向距离r；这个点在相机朝向上的距离是Z。两者都可以是以米为单位的绝对距离，但几何含义不同。例如某个点的距离为10米，与光轴夹角30°，Z就是约8.66米。

PriorDA的[官方几何增强示例](https://github.com/SpatialVision/Prior-Depth-Anything/blob/main/enhance_depth.py)中，`world_coords_points_to_depth`先把世界点变到相机坐标，再取相机坐标的第三分量（标准K矩阵下也等于投影前的第三分量），随后将该深度传给`Refiner.predict`。这明确展示了**Z深度接入约定**。模型接口本身不会识别或自动转换径向距离，能运行不代表几何正确。官方示例副本见`data/meta/geometry/priorda_enhance_depth.py`，重点为第27—56、104—110行。

[Hypersim官方说明](https://github.com/apple-aiml-research/ml-hypersim#working-with-the-hypersim-dataset)则明确：`depth_meters`是到光心的欧氏距离。此前本项目读取HDF5后直接采样，漏掉了转换。这是此前实现的问题。

## 使用真实相机参数，而不是统一焦距

[官方相机参数说明](https://github.com/apple-aiml-research/ml-hypersim/tree/main/contrib/mikeroberts3000)指出每场景参数可能不同，部分场景使用移轴/倾斜设置。已下载完整官方CSV（482行场景参数），覆盖本地全部65个场景。本地使用的65个场景有52种不同射线矩阵。

- 参数：`data/meta/geometry/metadata_camera_parameters.csv`，SHA256为`0b40e0884ba2458e7bdcdbb27de46a4ec6eacbfbbb4ef0d70188d78098cebdc9`。
- 官方像素射线示例副本：`data/meta/geometry/hypersim_rays.ipynb`。
- 采用每场景完整`M_cam_from_uv`矩阵，保留倾斜与偏移；没有把它简化成统一的fx/fy。

对原分辨率1024×768、从0开始的像素列x和行y，按官方示例取**像素中心**：

```text
u = 2*(x+0.5)/width - 1
v = 1 - 2*(y+0.5)/height
q = M_cam_from_uv @ [u, v, 1]
Z = r * (-q_z) / sqrt(q_x² + q_y² + q_z²)
```

Hypersim原相机朝向为负Z，所以输出正深度时用`-q_z`。倾斜相机的q_z可能随像素位置改变，不能直接用`r/||q||`。在原分辨率转换后才能缩放。`depth_meters`本来已经是米，**不再乘`meters_per_asset_unit`**；该系数用于资产坐标等其他量。

## 文件在哪里、怎么使用

独立缓存共约336MiB，路径：

```text
E:/sth_interesting/depth_extra/z_depth/
  original/<scene>/<camera>/<frame>.h5     # 原40张
  extra/<scene>/<camera>/<frame>.h5        # 新增180张
  original_pairs_z.csv                    # 原70对的Z协议清单
  extra_pairs_z.csv                       # 新232对的Z协议清单
```

每个HDF5仍使用`dataset`键，内容是原分辨率float32米制Z深度；属性记录`depth_definition=optical_axis_z`、`unit=m`、原始文件哈希和场景射线矩阵。原始径向距离HDF5没有覆盖。

新入口为[scripts/z_data.py](../scripts/z_data.py)，配置为[data/z_depth.json](../data/z_depth.json)。从项目根目录运行示例：

```python
import sys
sys.path.insert(0, 'scripts')
import z_data

rows = z_data.pairs('all')   # original / extra / all；共302对
row = rows[0]
gt_z_m, valid, rgb = z_data.load(row)

# x、y来自选点策略；仅沿用位置，重新从Z GT取测量值。
measured_z_m = z_data.measurements(row, x, y)
```

入口要求Z协议清单并核对清单哈希，拒绝标记为径向距离的旧清单；Hypersim还校验HDF5中的Z与米属性。VKITTI存储值乘0.01得到米，TartanAir按米读取；`load`统一输出米制Z。TartanAir保留原来的有效区域规则，排除≥1000米的远背景。

旧读取入口和旧对比脚本已删除。当前统一使用`z_data`与`scripts/run.py`，从Z GT重新提取测量值。旧进度、旧稀疏值、旧预测缓存没有导入。

重新执行转换与核验：

```powershell
& E:/pytorch_CUDA/Scripts/python.exe scripts/convert_hypersim_z.py
& E:/pytorch_CUDA/Scripts/python.exe -m unittest discover -s tests -p test_depth_geometry.py -v
```

## 已完成的检查

- 220张均已转换、重新读取核验；原文件SHA256不变，有效像素掩码不变。
- 全部65场景使用另一套官方`M_proj`投影矩阵交叉检查射线，最大回投误差为`2.28e-13`像素。
- Z反算径向距离的最大相对误差为`5.97e-8`，符合float32精度。
- 四项测试通过：离轴3-4-5关系、带倾斜/偏移相机的恒Z平面、官方投影与像素中心、拒绝旧径向清单。
- 302对图像全部经新入口读取，并各提取20个有效位置核验测量值。
- 按各帧有效像素的平均比例再平均，转换后比径向距离小约**7.35%**；本地场景像素的Z/r最小约0.757。两者是几何差异，**不是重建精度提升指标**。

记录见[汇总与逐场景矩阵](../results/depth_geometry/audit.json)、[逐图审计](../results/depth_geometry/conversion_audit.csv)。

![转换前后对比](../results/depth_geometry/conversion_comparison.png)

图从左到右为RGB、原径向距离r、转换后的Z、r−Z。中间两列每行共享米制色标，显示上限取该帧r的99分位；差值列使用单独色标。这张图只展示GT的几何转换，模型重建另见`results/main/`。

## 对历史实验与图注的影响

旧Hypersim实验是“输入径向距离、按径向距离GT评分”，未验证统一Z协议。仅把旧预测结果乘转换系数，不能代替用正确输入重新推理；这一轮Z推理已实际执行并核验。权重查表与其选参记录已退出当前方案，当前聚类固定使用α=0或1。

历史图中一些简称应这样理解：

- “仅位置聚类”：只指选点特征权重α=0；重建仍输入完整RGB与DA稠密先验。
- α只控制选点时DA相对逆深度特征的权重，不是实测深度系数或网络融合权重。
- “GT仅评价”不够准确，应为“完整GT作参考，其中选定N点用于仿真测距”；GT有效掩码也用于候选区域。
- 同色标只表示共享颜色映射，不证明距离定义一致；黑色区域需区分无效GT、远裁剪和预测显示掩码。
- 误差图显示饱和阈值不截断实际评分误差；单帧seed42结果不等于场景等权汇总结果。

当前流程：按四种固定策略选点 → 从Z GT取N个测量 → 完整PriorDA重建 → 共同未测区域评分。原开发集10张保留作后续开发，当前不选参；新增232张与原其余60张分开统计。减少对照和加入全图随机后，共同评价区域按当前四项重算。
