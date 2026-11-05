# 压缩感知与预训练深度先验：相关工作

目标是把导师提出的两条方向接起来：少量绝对测距值提供可靠的米制信息，现成模型提供完整场景结构，再研究怎样重建完整深度。这里没有训练新的轻量网络。

## 四篇值得区分的工作

| 工作 | 主要思想 | 与当前任务的关系 | 本轮状态 |
|---|---|---|---|
| Ma 等，Sparse Depth Sensing，IROS 2016 / 扩展版 IJRR 2019 | 利用人造环境中平面多、结构变化少的特性，从少量点测距恢复深度；建立与压缩感知和凸优化的联系 | 直接对应“测几个深度点，恢复完整深度” | 阅读原文与官方实现说明；未运行其 MATLAB/NESTA 代码 |
| Bora 等，CSGM，ICML 2017 | 用预训练生成器限制可能的解，再寻找能解释测量值的生成结果 | 说明压缩感知可以使用学习得到的先验，不一定只使用固定变换的稀疏性 | 理论背景；未运行原作者的 VAE/GAN 实验 |
| Dhar 等，Sparse-Gen，ICML 2018 | 在生成模型提供的结果之外，允许稀疏偏差，减轻模型表示能力不足的问题 | 为“现成模型先给结果，再重建误差”提供已有研究背景 | 思路参考；当前 DCT 误差修正不是 Sparse-Gen 的复现 |
| Viola 等，Marigold-DC，ICCV 2025 | 冻结现成单目深度扩散模型，在生成过程中用稀疏测距引导，输出米制深度 | 直接连接 RGB、测距与预训练生成先验，符合后续利用现成工具的方向 | 相关模型候选；本轮未下载它的权重或运行，不能列入实测对比 |

来源：[Ma 原文](https://arxiv.org/abs/1703.01398)、[官方 MATLAB 代码](https://github.com/sparse-depth-sensing/sparse-depth-sensing)；[CSGM 原文](https://proceedings.mlr.press/v70/bora17a.html)；[Sparse-Gen 原文](https://proceedings.mlr.press/v80/dhar18a.html)；[Marigold-DC 原文](https://openaccess.thecvf.com/content/ICCV2025/html/Viola_Marigold-DC_Zero-Shot_Monocular_Depth_Completion_with_Guided_Diffusion_ICCV_2025_paper.html)、[官方代码](https://github.com/prs-eth/Marigold-DC)。下载脚本为 scripts/fetch_cs_papers.py，sources.json 记录本地 PDF 的来源和 SHA256。

已下载的本地 PDF：[稀疏深度恢复](ma_sparse_depth.pdf)、[CSGM](bora2017_csgm.pdf)、[Sparse-Gen](dhar2018_sparsegen.pdf)、[Marigold-DC](viola2025_marigold_dc.pdf)。

## 本轮实际实现的两个对比项

**经典压缩感知重建（DCT）**：假设深度图在 DCT 中可以由相对少的系数表示，利用已有 PyLops FISTA 求解器，从已测位置约束这些系数，再还原完整深度。它是经典稀疏恢复参考，不是 Ma 论文的专门算法。

**PriorDA＋压缩感知误差修正**：保留完整 PriorDA 预训练模型，让它输出米制深度 D₀。在测距位置计算真实测量与 D₀ 的差，只对这张误差图使用 DCT 稀疏恢复，最后加回 D₀。新增部分是标准稀疏恢复与现有模型的组合，不称为已经发表或具有理论保证的新方法。

两项都使用相同的原分辨率点测距，求解器为 [PyLops FISTA](https://pylops.readthedocs.io/en/stable/api/generated/pylops.optimization.sparsity.fista.html)。DCT 由 SciPy 提供，采样算子只取原图的已测位置，不创建巨大的稠密矩阵。参数仅在开发场景选择。

## 理论不能直接套用的地方

CSGM 的主要恢复保证涉及随机高斯测量等条件。当前 A 是“取出少量像素”，不是高斯随机投影；PriorDA 也是条件深度重建网络，不是 CSGM 中可直接优化潜变量的生成器。因此不能套用其测量数量保证，也不能把 PriorDA 的任何后处理都叫作生成式压缩感知。

DCT 稀疏性只是本轮的建模假设。深度断层、遮挡和模型误差可能不满足它；若实验没有提升，要保留结果，不能因为使用了压缩感知就预先宣称重建更好。

具体实测结果和操作步骤见 [完整实验报告](../../results/recon/report.md)。
