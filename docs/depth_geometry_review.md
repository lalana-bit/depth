# 欧氏距离转换为光轴 Z 深度

Hypersim 原始的 `depth_meters` 记录光心到表面点的直线距离 $r$。PriorDA 的米制测点和本项目的训练真值采用光轴方向的深度 $Z$。如果射线和光轴夹角是 $\theta$，则 $Z=r\cos\theta$。例如同样是 10 m 的测距值，如果射线和光轴夹角为 30°，对应的 Z 约为 8.66 m。正对相机的平墙在各像素处的 Z 相同，画面边缘的直线距离更长。[Hypersim 深度说明](https://github.com/apple-aiml-research/ml-hypersim#working-with-the-hypersim-dataset) · [PriorDA 几何增强示例](https://github.com/SpatialVision/Prior-Depth-Anything/blob/main/enhance_depth.py)

## 逐像素计算

对行 $y$、列 $x$ 和图像宽高 $W,H$，先取像素中心在归一化成像平面上的坐标，再用该场景的 `M_cam_from_uv` 计算相机射线。

```text
u = 2 * (x + 0.5) / W - 1
v = 1 - 2 * (y + 0.5) / H
q = M_cam_from_uv @ [u, v, 1]
Z = r * (-q_z) / norm(q)
```

除以 $\lVert q\rVert$ 将射线归一化。Hypersim 相机看向自身坐标系的负 Z 方向，因此用 $-q_z$ 得到正的前向深度。完整场景矩阵可以处理倾斜、偏移等不同投影设置。[官方标定说明](https://github.com/apple-aiml-research/ml-hypersim/tree/main/contrib/mikeroberts3000) · [转换实现](../scripts/depth_geometry.py)

完整训练下载流程会在原始分辨率写出 float32 的 Z 深度，HDF5 属性为 `depth_definition=optical_axis_z`、`unit=m`，无效像素填 0。读入训练时再次核对类型、单位和 RGB 配对尺寸。[训练数据下载](hypersim_full_train.md)

历史样本的几何核对保存在 [转换审计](../results/depth_geometry/audit.json) 和 [径向距离与 Z 的对比图](../results/depth_geometry/conversion_comparison.png)。
