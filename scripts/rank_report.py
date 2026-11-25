"""Summarize the paired depth-rank sampling trial and render its held-out examples."""
import argparse
from collections import defaultdict
from pathlib import Path

import runtime
import numpy as np

from experiment import paired_interval, read_csv, write_csv
from sampling import COUNTS, normalize


DATASETS = {"hypersim": "Hypersim", "tartanair": "TartanAir", "vkitti": "Virtual KITTI 2"}
BASELINE = "depth_cluster"
CANDIDATE = "hybrid_rank"
METHODS = (BASELINE, CANDIDATE)
LABELS = {BASELINE: "原位置＋深度聚类", CANDIDATE: "深度值与排序混合聚类"}
PRIMARY = {"absrel_pct": "AbsRel（%）", "rmse_m": "RMSE（米）"}
DIAGNOSTICS = {
    "far_absrel_pct": ("远处 AbsRel（%）", 1),
    "far_rmse_m": ("远处 RMSE（米）", 1),
    "sample_far_fraction": ("远处采样占比（%）", 100),
    "sample_near_fraction": ("近处采样占比（%）", 100),
    "coverage_p90": ("空间覆盖距离 P90（像素）", 1),
}


def paired_results(scenes):
    values = defaultdict(dict)
    for row in scenes:
        if row["method"] not in METHODS:
            continue
        group = (row["dataset"], int(row["points"]), row["method"])
        if row["scene"] in values[group]:
            raise ValueError(f"Duplicate scene data in {group}: {row['scene']}")
        values[group][row["scene"]] = row

    rows = []
    for dataset in DATASETS:
        for count in COUNTS:
            baseline = values[dataset, count, BASELINE]
            candidate = values[dataset, count, CANDIDATE]
            if not baseline or baseline.keys() != candidate.keys():
                raise ValueError(f"Incomplete scene pairs: {dataset} / {count}")
            keys = sorted(baseline)
            for metric in PRIMARY:
                a = np.array([float(candidate[k][metric]) for k in keys])
                b = np.array([float(baseline[k][metric]) for k in keys])
                stat = paired_interval(a, b)
                interpretation = "区间跨零，证据不足"
                if len(keys) < 5:
                    stat.update(ci_low="", ci_high="")
                    interpretation = "仅描述，独立场景不足"
                elif stat["ci_high"] < 0:
                    interpretation = "混合方案误差较低"
                elif stat["ci_low"] > 0:
                    interpretation = "混合方案误差较高"
                rows.append(dict(
                    dataset=dataset, points=count, metric=metric, baseline_mean=float(b.mean()),
                    candidate_mean=float(a.mean()), difference=float(a.mean()-b.mean()),
                    median_scene_difference=float(np.median(a-b)), **stat, interpretation=interpretation,
                ))
    return rows


def diagnostics(frames):
    available = {
        metric: (label, scale) for metric, (label, scale) in DIAGNOSTICS.items()
        if all(row.get(metric) not in (None, "") for row in frames)
    }
    if not available:
        return [], []

    by_scene = defaultdict(list)
    for row in frames:
        group = (row["dataset"], int(row["points"]), row["method"], row["scene"])
        by_scene[group].append([float(row[metric]) * scale for metric, (_, scale) in available.items()])
    by_method = defaultdict(list)
    for (dataset, count, method, _), frame_values in by_scene.items():
        by_method[dataset, count, method].append(np.mean(frame_values, axis=0))

    columns = [label for label, _ in available.values()]
    rows = []
    for dataset in DATASETS:
        for count in COUNTS:
            for method in METHODS:
                scenes = by_method[dataset, count, method]
                rows.append((dataset, count, method, np.mean(scenes, axis=0)))
    return columns, rows


def metric_plots(comparisons, target):
    import matplotlib.pyplot as plt

    paths = []
    for metric, label in PRIMARY.items():
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
        for ax, (dataset, display) in zip(axes, DATASETS.items()):
            rows = [r for r in comparisons if r["dataset"] == dataset and r["metric"] == metric]
            ax.plot(COUNTS, [r["baseline_mean"] for r in rows], marker="o", label=LABELS[BASELINE])
            ax.plot(COUNTS, [r["candidate_mean"] for r in rows], marker="s", label=LABELS[CANDIDATE])
            ax.set(title=f"{display} · {rows[0]['scene_groups']} 个场景", xticks=COUNTS,
                   xlabel="真实 Z 测距点数", ylabel=label)
            ax.grid(alpha=.25)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=2)
        path = target / f"{metric}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths


def frame_plot(bundle, count, rows, target):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    with np.load(bundle, allow_pickle=False) as arrays:
        rgb, gt = arrays["rgb"], arrays["gt"]
        valid = arrays["valid"].astype(bool, copy=False)
        mono = normalize(arrays["mono"], valid)
        transformed = arrays["transformed"]
        held_out = valid & ~arrays[f"excluded_{count}"].astype(bool, copy=False)
        samples = {m: arrays[f"sample_{m}_{count}"].ravel() for m in METHODS}
        predictions = {m: arrays[f"pred_{m}_{count}"] for m in METHODS}

    masked_depth = np.ma.masked_where(~valid, gt)
    errors = {m: np.abs(p - gt) for m, p in predictions.items()}
    lo, hi = np.percentile(gt[valid], [1, 99])
    depth_scale = Normalize(float(lo), max(float(lo) + 1e-6, float(hi)), clip=True)
    held_out_errors = np.concatenate([error[held_out] for error in errors.values()])
    error_limit = max(.01, float(np.percentile(held_out_errors, 95)))
    depth_cmap = plt.get_cmap("turbo").with_extremes(bad="black")
    error_cmap = plt.get_cmap("magma").with_extremes(bad="black")
    prior_cmap = plt.get_cmap("viridis").with_extremes(bad="black")

    fig = plt.figure(figsize=(15, 10))
    fig.subplots_adjust(left=.04, right=.88, bottom=.04, top=.90, wspace=.18, hspace=.35)
    grid = fig.add_gridspec(3, 12, height_ratios=(.80, 1, 1))
    inputs = [fig.add_subplot(grid[0, i:i+3]) for i in range(0, 12, 3)]
    methods = [[fig.add_subplot(grid[i, j:j+4]) for j in range(0, 12, 4)] for i in (1, 2)]
    fig.suptitle(f"{bundle.stem} · {count} 个 Z 测距点 · 同一个 PriorDA 重建模型")
    inputs[0].imshow(rgb)
    inputs[0].set_title("RGB")
    depth = inputs[1].imshow(masked_depth, cmap=depth_cmap, norm=depth_scale)
    inputs[1].set_title("完整 Z 真值")
    inputs[2].imshow(np.ma.masked_where(~valid, mono), cmap=prior_cmap, vmin=0, vmax=1)
    inputs[2].set_title("DA 逆深度归一化值")
    prior = inputs[3].imshow(np.ma.masked_where(~valid, transformed), cmap=prior_cmap, vmin=0, vmax=1)
    inputs[3].set_title("混合后的聚类特征")

    for method, axes in zip(METHODS, methods):
        points, reconstruction, error = axes
        y, x = np.divmod(samples[method], gt.shape[1])
        points.set(xlim=(-.5, gt.shape[1]-.5), ylim=(gt.shape[0]-.5, -.5), aspect="equal")
        points.set_facecolor("black")
        points.scatter(x, y, c=gt[y, x], cmap=depth_cmap, norm=depth_scale, s=13, linewidths=0)
        points.set_title(f"{LABELS[method]}\n输入稀疏 Z 点")
        reconstruction.imshow(np.ma.masked_where(~valid, predictions[method]), cmap=depth_cmap, norm=depth_scale)
        row = rows[method]
        reconstruction.set_title(f"原始重建\nAbsRel {float(row['absrel_pct']):.2f}% · RMSE {float(row['rmse_m']):.2f} 米")
        error_image = error.imshow(np.ma.masked_where(~held_out, errors[method]),
                                   cmap=error_cmap, vmin=0, vmax=error_limit)
        error.set_title("共同未测区域的绝对误差")

    for ax in inputs + [ax for row in methods for ax in row]:
        ax.set(xticks=[], yticks=[])
    fig.colorbar(prior, cax=fig.add_axes([.91, .69, .012, .18]), label="相对特征值")
    fig.colorbar(depth, cax=fig.add_axes([.91, .39, .012, .18]), label="Z 深度（米）")
    fig.colorbar(error_image, cax=fig.add_axes([.91, .09, .012, .18]), label="绝对误差（米）")
    fig.savefig(target, dpi=120)
    plt.close(fig)


def example_plots(frames, source, target):
    index = {
        (f"{row['dataset']}_{row['scene']}_{row['frame']}", int(row["points"]), row["method"]): row
        for row in frames
    }
    paths = {}
    for bundle in sorted(source.glob("*.npz")):
        paths[bundle.stem] = []
        for count in COUNTS:
            rows = {m: index[bundle.stem, count, m] for m in METHODS}
            path = target / f"{bundle.stem}_{count}.png"
            frame_plot(bundle, count, rows, path)
            paths[bundle.stem].append(path)
    return paths


def write_report(target, comparisons, frames, curves, examples):
    n_frames = len({(r["dataset"], r["scene"], r["sequence"], r["frame"]) for r in frames})
    lines = [
        "# 单次采样试验：混合 DA 逆深度值和排序",
        "",
        "原方法用像素位置 (x, y) 和 DA V2 的相对逆深度做 K-means 聚类，每簇取一个接近中心的真实像素。",
        "试验方法先按每张图给逆深度排位，给相同值分配平均名次。逆深度值和名次各自按 1%/99% 分位缩放到 0–1，然后各取一半。混合特征进入原聚类函数时沿用同样的归一化。",
        "这样可以拉开原来数值挤在一起的区域，同时保留原始逆深度差异。排名也可能拉大平坦区域的微小预测波动，因此用实际重建检验。",
        "",
        "两种方案使用相同的候选池、随机种子、K-means++ 设置和深度权重 α=1。混合比例固定为 50/50。",
        "选点后各取 20、50 或 100 个沿光轴的米制 Z 测量。完整 RGB、原始 DA V2 先验和稀疏 Z 输入同一套冻结的 PriorDA。",
        "混合特征只参与选点。GT 的有效区域用于模拟可返回测距的像素，GT 数值用于生成所选点的测量和评分。",
        "",
        "## 重建结果",
        "",
        f"本次复用现有的 {n_frames} 张新增场景图片。每档点数用同帧两种方案都未测的有效像素评分，原方法的预测也在这个区域重新评分。先平均同一场景的图片，再给每个场景相同权重。",
        "AbsRel 衡量相对误差，RMSE 对较大的米制误差更敏感，两项均越低越好。配对变化按场景重抽样给出 95% 区间，负号代表误差下降。",
        "Virtual KITTI 2 有两个地点，其结果用于描述这两个地点。",
        "",
        "| 数据集 | 点数 | 指标 | 原方法 | 混合方法 | 相对变化 | 95% 区间 | 混合方案胜出场景 |",
        "|---|---:|---|---:|---:|---:|---|---|",
    ]
    for row in comparisons:
        interval = (f"{row['ci_low']:+.1f}% 至 {row['ci_high']:+.1f}%"
                    if row["ci_low"] != "" else "仅描述")
        lines.append(
            f"| {DATASETS[row['dataset']]} | {row['points']} | {PRIMARY[row['metric']]} | "
            f"{row['baseline_mean']:.3f} | {row['candidate_mean']:.3f} | {row['relative_change_pct']:+.1f}% | "
            f"{interval} | {row['wins']}/{row['scene_groups']} |"
        )
    lines.extend(["", "### 按场景配对的结果", ""])
    for dataset, display in DATASETS.items():
        intervals = []
        for metric, label in PRIMARY.items():
            rows = [r for r in comparisons if r["dataset"] == dataset and r["metric"] == metric]
            outcomes = "，".join(f"{r['points']} 点{r['interpretation']}" for r in rows)
            intervals.append(f"{label}在 {outcomes}。")
        lines.append(f"- {display}。" + "".join(intervals))

    columns, rows = diagnostics(frames)
    if columns:
        lines.extend([
            "", "## 采样和远处重建诊断", "",
            "下表先平均同一场景的图片，再按场景等权。远处像素的 Z 深度达到该图有效区域的第 75 百分位，近处像素在第 25 百分位以下。",
            "空间覆盖距离 P90 是每隔 8 像素在有效区域查找最近测距点所得距离的第 90 百分位。值越小，图中大部分区域到最近测距点的距离越短。像素距离按数据集分别解读。",
            "",
            "| 数据集 | 点数 | 方法 | " + " | ".join(columns) + " |",
            "|---|---:|---|" + "---:|" * len(columns),
        ])
        for dataset, count, method, values in rows:
            lines.append(f"| {DATASETS[dataset]} | {count} | {LABELS[method]} | "
                         + " | ".join(f"{value:.3f}" for value in values) + " |")

    def link(path, label):
        return f"[{label}]({path.relative_to(target).as_posix()})"

    lines.extend([
        "", "## 对比图与记录", "",
        "- " + " · ".join(link(path, label) for path, label in zip(curves, PRIMARY.values())),
        "- [逐图指标](frames.csv) · [场景均值](scenes.csv) · [汇总](summary.csv) · [配对统计](confidence.csv)",
    ])
    metadata = [link(target / f"{name}.json", label) for name, label in
                (("protocol", "实验配置"), ("run", "运行记录"), ("audit", "数据核验"))
                if (target / f"{name}.json").exists()]
    if metadata:
        lines.append("- " + " · ".join(metadata))
    if examples:
        lines.extend([
            "",
            "同一张图上的真值、输入稀疏点和重建共用米制色标，两种方案的误差也共用色标。点标记已放大以便查看。",
            "重建图显示 PriorDA 原始输出。误差图排除了两个方法的采样点，颜色在共同误差分布的 95% 分位饱和，评分使用原始误差。",
            "",
        ])
        for name, paths in examples.items():
            lines.append(f"- {name} · " + " · ".join(link(path, f"{count} 点") for count, path in zip(COUNTS, paths)))
    (target / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=runtime.ROOT / "results/rank_sampling")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "Microsoft YaHei"
    matplotlib.rcParams["axes.unicode_minus"] = False

    target = args.results
    frames = [r for r in read_csv(target / "frames.csv") if r["subset"] == "extra" and r["method"] in METHODS]
    scenes = [r for r in read_csv(target / "scenes.csv") if r["subset"] == "extra" and r["method"] in METHODS]
    comparisons = paired_results(scenes)
    plots = target / "plots"
    plots.mkdir(exist_ok=True)
    curves = metric_plots(comparisons, plots)
    examples = example_plots(frames, target / "examples", plots)
    write_csv(target / "confidence.csv", comparisons)
    write_report(target, comparisons, frames, curves, examples)
    print(target / "report.md")


if __name__ == "__main__":
    main()
