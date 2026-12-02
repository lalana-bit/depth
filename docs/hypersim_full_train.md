# Hypersim 官方完整训练集下载

目标是 Hypersim v1 公开划分中 `train` 的全部 **59,543 对 RGB–深度、365 个场景**。文件保存在 `E:/sth_interesting/hypersim_train/`。完整划分数量以 Apple 官方表为准。[Hypersim 论文](https://openaccess.thecvf.com/content/ICCV2021/papers/Roberts_Hypersim_A_Photorealistic_Synthetic_Dataset_for_Holistic_Indoor_Scene_Understanding_ICCV_2021_paper.pdf)

下载程序从 Apple 的场景 ZIP 按字节读取原始 HDR 彩色图、径向深度和色调映射需要的实体标记。RGB 按 Apple 的曝光和 gamma 方法生成，保存为 RGB PNG。深度在原分辨率用官方相机矩阵转换成 float32 米制光轴 Z，写入压缩 HDF5 的 `dataset`，无有效几何的位置为 0。[官方下载说明](https://github.com/apple-aiml-research/ml-hypersim#downloading-the-hypersim-dataset) · [官方色调映射算法](https://github.com/apple-aiml-research/ml-hypersim/blob/main/code/python/tools/scene_generate_images_tonemap.py)

每个场景的 `train/<scene>/pairs.csv` 是已保存的配对记录，包含源 ZIP、源成员路径、RGB 和深度的 SHA-256。根目录的 `download.stdout.log` 记录后台下载输出，`download_progress.json` 会随场景完成而更新，正在处理的场景可在各自的配对表中查看。全部场景齐了以后，根目录会写入总配对表 `pairs.csv` 和 `complete.json`。同一个目标目录可以续传。程序在目标盘剩余空间少于 20 GiB 时暂停写入。

后台校验脚本等待下载结束，必要时补跑缺项，再读取所有 RGB 和深度文件核对 SHA-256。`verification.json` 标记最终状态，`verified` 表示 59,543 对均通过全量校验。

历史 215 张 Hypersim 评测图中，176 张来自官方训练拆分的场景。新训练流程会按场景单独留出验证集。后续泛化评估使用官方验证／测试场景或真实 RGB 与对齐后的米制深度。[历史评测配对表](../data/legacy_eval_pairs.csv)

```powershell
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/download_hypersim_train.py
& E:/pytorch_CUDA/Scripts/python.exe -B scripts/download_hypersim_train.py --verify
```
