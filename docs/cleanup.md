# 项目整理记录

本次整理没有改变原始深度、现有采样位置或正式实验结论。

## 规模变化

| 项目 | 整理前 | 整理后 |
|---|---:|---:|
| 文件总大小，按逻辑大小统计 | 2.82 GiB | 约 1.43 GiB |
| scripts 下 Python 程序 | 35 | 21 |
| 单独的旧实验结果目录 | 多个重复与退出主线的分支 | 三类正式结果 |

减少约 **1.39 GiB（1426 MiB）**。模型权重中存在硬链接，以上是文件大小之和；不将硬链接副本当作重复释放的物理空间。精确字节与原始哈希记录在 results/integrity.json。

## 删除、合并了什么

- 删除已退出主线的 TV、RGB-TV、自训轻量网络及其权重、代码和结果。
- 删除两项手写稳定化分支及其开发脚本、临时结果和专用测试。
- 原四项和原六项结果不再各保留整套重复图片。原六项 1260 条指标保留在 results/recon/reference.csv，正式八项在 frames.csv；均通过原数值核验。
- 删除整批可再生成的 PriorDA 原始输出缓存。保留全部输入/输出哈希、固定单目先验，以及 24 份代表帧原分辨率数组。
- 删除重复进度 JSON/CSV、旧报告入口、一次性诊断脚本和本次临时整理脚本。
- 重建工具中的四项旧主程序改为公共函数，五个分散的核验入口合并为一个 audit.py；迭代预算检查并入 reconstruct.py --convergence。
- 原有 PPT 和汇报稿移入 docs/history，保留原文件。
- 运行依赖、官方源代码与许可、模型权重、固定 DA V2 先验均保留。依赖包内部的编译缓存也保留，避免误删依赖内容。

最后一轮更广的递归清理曾被自动审批拒绝，理由是可能误删需追溯的历史结果。随后核对了剩余目标，只删除本次生成的临时脚本、项目字节码和空目录；依赖内部缓存不再删除。

## 当前路径

| 原路径或入口 | 当前位置 |
|---|---|
| results/cs | results/recon |
| results/sampling_prior | results/grid_random |
| results 根目录的采样 CSV、图和报告 | results/sampling |
| results/prior_compare/frames.csv | results/recon/reference.csv |
| cs_experiment.py | reconstruct.py |
| cs_report.py | report.py |
| prior_reconstruct.py 中的公共函数 | recon_utils.py |
| compare_sampling_prior.py | compare_sampling.py |
| sampling_prior_report.py | sampling_report.py |
| 多个 audit 脚本 | audit.py |

## 新的图像组织

- results/recon/plots：8 场景×3 档点数，每组八项重建同屏图和误差图，共 **48 张**。
- results/recon/methods：8 项方法，各有同一室内帧与同一室外帧的 500 点对照，共 **16 张**。
- results/grid_random/plots：同一完整 PriorDA 下的网格与随机对照，共 **24 张**。
- results/sampling/plots：原四种选点的点位图，共 24 张。

入口统一在根目录 [COMPARISON.md](../COMPARISON.md)。图片均展示真实计算结果，不用新生成图像替代科学数据。

## 核验

- 1181 个原始数据、稀疏样本和固定单目先验文件，SHA256 未变。
- 840 份稀疏深度的点数和值核验通过。
- 主重建 1680 条、网格/随机 420 条正式指标未变。
- 原六项 1260 条主指标仍逐项一致。
- 代表帧八项方法共 192 组指标重新计算，与 CSV 一致。
- 删除缓存后，对随机和网格各重新推理一例，与保留的原分辨率结果精确一致。
- 当前 **14 项测试全部通过**。移除的稳定化测试属于已删除分支，不再计入当前测试数量。
- 本地文档链接、官方源代码/权重、四篇论文哈希核验通过。

运行 `python scripts/audit.py` 可再次核验。重跑正式推理默认不保留整批原始网络输出，确有需要时使用 `--keep-cache`。
