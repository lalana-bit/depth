"""Small, reproducible, model-free metric depth sampling experiment."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps'))
import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, sobel, binary_dilation
from scipy.spatial import cKDTree

STRATEGIES = ['grid', 'random', 'stratified', 'edge_guided']


def rgb_edges(rgb_path, valid):
    gray = np.asarray(Image.open(rgb_path).convert('L'), dtype=np.float32) / 255
    assert gray.shape == valid.shape
    smooth = gaussian_filter(gray, sigma=1)
    magnitude = np.hypot(sobel(smooth, axis=0), sobel(smooth, axis=1))
    threshold = max(float(np.percentile(magnitude[valid], 85)), 1e-6)
    return binary_dilation(magnitude >= threshold, iterations=1) & valid


def depth_edges(depth, valid):
    # Only for offline evaluation, never consulted when choosing sample locations.
    edge = np.zeros(valid.shape, dtype=bool)
    for axis in [0, 1]:
        a = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        b = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        jumps = valid[a] & valid[b] & (np.abs(depth[a]-depth[b]) > .05*np.maximum(np.minimum(depth[a], depth[b]), 1e-6))
        edge[a] |= jumps
        edge[b] |= jumps
    return binary_dilation(edge, iterations=2) & valid


def partition_cells(height, width, count):
    """Exactly count rectangular cells, with roughly square cell shapes."""
    bands = max(1, min(height, int(round(np.sqrt(count * height / width)))))
    bands = max(bands, int(np.ceil(count / width)))
    edges = np.linspace(0, height, bands + 1, dtype=int)
    for band in range(bands):
        columns = count // bands + (band < count % bands)
        xs = np.linspace(0, width, columns + 1, dtype=int)
        for col in range(columns):
            yield edges[band], edges[band + 1], xs[col], xs[col + 1]


def select_points(valid, count, strategy, rng, edges=None):
    h, w = valid.shape
    available = np.flatnonzero(valid)
    if len(available) < count:
        raise ValueError(f'Need {count} valid pixels; only {len(available)} available')
    if strategy == 'edge_guided':
        base_count = int(round(count * .70))
        base, fallback = select_points(valid, base_count, 'stratified', rng)
        eligible = valid.copy()
        eligible.flat[base] = False
        candidates = np.flatnonzero(eligible & edges)
        edge_count = min(count-base_count, len(candidates))
        extra = rng.choice(candidates, edge_count, replace=False)
        selected = np.concatenate([base, extra])
        if len(selected) < count:
            remaining = np.setdiff1d(available, selected)
            selected = np.concatenate([selected, rng.choice(remaining, count-len(selected), replace=False)])
        return selected, fallback
    if strategy == 'random':
        return rng.choice(available, count, replace=False), 0
    selected = []
    empty = 0
    for y0, y1, x0, x1 in partition_cells(h, w, count):
        ys, xs = np.nonzero(valid[y0:y1, x0:x1])
        if not len(ys):
            empty += 1
            continue
        if strategy == 'grid':
            # Use the valid pixel nearest the cell centre, not a fabricated value.
            index = np.argmin((ys - (y1-y0-1)/2)**2 + (xs - (x1-x0-1)/2)**2)
        else:
            index = rng.integers(len(ys))
        selected.append((ys[index]+y0)*w + xs[index]+x0)
    if empty:
        remaining = np.setdiff1d(available, np.asarray(selected, dtype=np.int64), assume_unique=False)
        # Empty cells (e.g. sky) cannot provide a real measurement.
        # Fill from unused valid pixels, explicitly recording the fallback count.
        if strategy == 'grid':
            indices = np.linspace(0, len(remaining)-1, empty, dtype=int)
            selected.extend(remaining[indices])
        else:
            selected.extend(rng.choice(remaining, empty, replace=False))
    return np.asarray(selected, dtype=np.int64), empty


def draw_preview(rgb_path, depth, valid, selections, out, dataset, count):
    h, w = depth.shape
    thumb_w = 420
    thumb_h = round(h * thumb_w / w)
    panel = Image.new('RGB', (thumb_w * 5, thumb_h + 62), 'white')
    rgb = Image.open(rgb_path).convert('RGB').resize((thumb_w, thumb_h))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 6), f'{dataset} | {count} measured points | marks enlarged for visibility', fill='black')
    panel.paste(rgb, (0, 60))
    draw.text((8, 32), 'RGB', fill='black')
    lo, hi = np.percentile(depth[valid], [1, 99])
    for j, strategy in enumerate(STRATEGIES, start=1):
        background = Image.blend(rgb, Image.new('RGB', rgb.size, 'black'), 0.65)
        marks = ImageDraw.Draw(background)
        for flat in selections[strategy]:
            y, x = divmod(int(flat), w)
            t = float(np.clip((depth[y, x]-lo)/max(float(hi-lo), 1e-6), 0, 1))
            color = (int(255*t), int(230*(1-t)), 255)
            px, py = (x+0.5)*thumb_w/w, (y+0.5)*thumb_h/h
            marks.ellipse((px-1.7, py-1.7, px+1.7, py+1.7), fill=color)
        panel.paste(background, (j*thumb_w, 60))
        draw.text((j*thumb_w+8, 32), strategy, fill='black')
    panel.save(out)


def evaluate(depth, valid, edges, gt_edges, selections):
    """Same held-out query pixels for all four strategies; no sampled pixel scored."""
    h, w = depth.shape
    evaluation = np.zeros(valid.shape, dtype=bool)
    evaluation[4::8, 4::8] = True
    evaluation &= valid
    for points in selections.values():
        evaluation.flat[points] = False
    qy, qx = np.nonzero(evaluation)
    assert len(qy) > 0
    truth = depth[qy, qx].astype(np.float64)
    on_boundary = gt_edges[qy, qx]
    results = {}
    for strategy, points in selections.items():
        py, px = np.unravel_index(points, valid.shape)
        distances, indices = cKDTree(np.column_stack([py, px])).query(np.column_stack([qy, qx]))
        predicted = depth[py[indices], px[indices]].astype(np.float64)
        error = np.abs(predicted-truth)
        results[strategy] = dict(eval_pixels=len(qy), coverage_mean_px=float(distances.mean()),
            coverage_p95_px=float(np.percentile(distances, 95)),
            rgb_edge_sample_pct=float(edges[py, px].mean()*100),
            nn_mae_m=float(error.mean()), nn_rmse_m=float(np.sqrt(np.mean(error**2))),
            nn_absrel_pct=float(np.mean(error/truth)*100),
            depth_edge_eval_pixels=int(on_boundary.sum()),
            nn_depth_edge_mae_m=float(error[on_boundary].mean()) if on_boundary.any() else float('nan'))
    return results


def write_report(records, output):
    metrics = ['coverage_mean_px', 'coverage_p95_px', 'rgb_edge_sample_pct',
               'nn_mae_m', 'nn_rmse_m', 'nn_absrel_pct', 'nn_depth_edge_mae_m']
    scene_averages = []
    for dataset, scene, count, strategy in sorted({(r['dataset'],r['scene'],r['points'],r['strategy']) for r in records}):
        subset=[r for r in records if (r['dataset'],r['scene'],r['points'],r['strategy'])==(dataset,scene,count,strategy)]
        scene_averages.append(dict(dataset=dataset,scene=scene,points=count,strategy=strategy,frames=len(subset),
            **{m:float(np.nanmean([r[m] for r in subset])) for m in metrics}))
    with (output/'scenes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(scene_averages[0]));writer.writeheader();writer.writerows(scene_averages)
    averages = []
    for dataset in ['hypersim', 'vkitti']:
        for count in [100, 500, 2000]:
            for strategy in STRATEGIES:
                subset = [r for r in scene_averages if r['dataset']==dataset and r['points']==count and r['strategy']==strategy]
                averages.append(dict(dataset=dataset, points=count, strategy=strategy, scenes=len(subset), frames=sum(r['frames'] for r in subset),
                    **{m:float(np.nanmean([r[m] for r in subset])) for m in metrics}))
    with (output/'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(averages[0])); writer.writeheader(); writer.writerows(averages)
    labels=dict(grid='均匀', random='随机', stratified='分区随机', edge_guided='分区随机＋RGB 边缘')
    lines=['# 四种采样方法的轻量对比', '',
        '每种方法使用相同点数。edge_guided 用 70% 点分区随机保证覆盖，再用 30% 点优先测 RGB 边缘；这个比例是固定的初始设置，没有根据 GT 误差调参。', '',
        '## 指标用人话解释', '',
        '- 覆盖距离：还没测的位置，离最近测量点有多远。越小通常越容易借到附近的距离信息；单位像素，只在同一数据集、相同点数内比较。',
        '- 覆盖 P95：95% 的测试位置离采样点不超过这个距离，越小越好。',
        '- RGB 边缘选点比例：多少点落在图像边缘附近。它用于确认边缘引导确实起作用，不是越高就一定越好。',
        '- 最近邻补全：每个未测位置直接借用距离它最近的测量点的深度，不训练模型。',
        '- MAE：补全距离平均差了多少米，越小越好。',
        '- RMSE：也以米为单位，更容易受少量大错误影响，越小越好。',
        '- AbsRel：平均相对误差，表中写成百分比，越小越好。',
        '- 深度边界 MAE：只看真实深度发生跳变的附近区域，检查物体前后交界处的误差。', '',
        '## 结果', '', '先计算每个场景的帧平均，再给每个场景相同权重求平均；避免原有场景 20 帧压过新增场景 5 帧。未合并室内和室外。逐场景结果见 scenes.csv。', '']
    for dataset in ['hypersim', 'vkitti']:
        for count in [100,500,2000]:
            subset=[r for r in averages if r['dataset']==dataset and r['points']==count]
            lines.extend([f'### {dataset}：每图 {count} 点', '',
                '| 方法 | 覆盖距离↓ px | 覆盖 P95↓ px | RGB边缘点 % | MAE↓ m | RMSE↓ m | AbsRel↓ % | 深度边界MAE↓ m |',
                '|---|---:|---:|---:|---:|---:|---:|---:|'])
            for r in subset:
                lines.append('| '+labels[r['strategy']]+' | '+' | '.join(f'{r[m]:.3f}' for m in metrics)+' |')
            base=next(r for r in subset if r['strategy']=='stratified')
            hybrid=next(r for r in subset if r['strategy']=='edge_guided')
            change=(hybrid['nn_mae_m']/base['nn_mae_m']-1)*100
            verb='增加' if change>=0 else '降低'
            lines.extend(['', f'边缘引导相比分区随机，最近邻 MAE {verb} {abs(change):.1f}%。这不是保证改善的策略，需如实看各组结果。', ''])
    lines.extend(['## 如何计算与限制', '',
        '- 原始图上每隔 8 像素取一个固定测试位置，先排除无效 GT，再排除四种方法所有已测点的并集。四种方法在完全相同、都没测过的位置评估；这是为了轻量，不是全像素评测。',
        '- RGB 转灰度、Gaussian sigma=1 平滑、Sobel 梯度；有效区域内梯度最高约 15% 的位置膨胀 1 像素作为 RGB 边缘。候选不够时使用其他有效点补足。',
        '- 深度边界仅用于离线评分：相邻有效像素差值超过两者较小深度的 5%，再向周边扩展 2 像素。选点不会读取这个 GT 边界。',
        '- VKITTI 远裁剪值 65535 不参与采样和评价。其他有效深度保留；未额外限制为 80 米。Hypersim 与 VKITTI 深度定义不同，分开报告。',
        '- 已增加多个场景，但每个场景图片仍较少、仅一个随机种子；没有独立的大规模测试集，也没有证明统计显著性。室外相同地点的不同天气不算不同场景。',
        '- RGB 边缘不等于几何边界；纹理、阴影也会吸引采样点。边缘选点更多却误差更大也是正常结果。',
        '- 最近邻只是一把统一的简单尺子，它可能偏好覆盖均匀的分布；换成其他插值或模型，排名可能变化。',
        '- 所有采样策略均利用已知 GT 有效区域排除不可测位置，这是本次合成数据协议；真实传感器不一定能提前知道有效区域。', ''])
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    return averages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='results/sampling', help='Sampling tables and preview directory')
    args = parser.parse_args()
    source = ROOT / 'data'
    output = ROOT / args.output
    output.mkdir(exist_ok=True)
    (output / 'plots').mkdir(exist_ok=True)
    with (source / 'pairs.csv').open(encoding='utf-8-sig') as f:
        pairs = list(csv.DictReader(f))
    records = []
    previewed = set()
    for row in pairs:
        path = source / row['depth']
        if path.suffix == '.h5':
            with h5py.File(path) as f:
                depth = f['dataset'][:].astype(np.float32)
            valid = np.isfinite(depth) & (depth > 0)
        else:
            raw = np.asarray(Image.open(path))
            depth = raw.astype(np.float32) * np.float32(row['meters_per_unit'])
            valid = (raw > 0) & (raw < 65535) & np.isfinite(depth)
        h, w = depth.shape
        frame = row['frame']
        dataset = row['dataset']
        scene = row['scene']
        edges = rgb_edges(source / row['rgb'], valid)
        gt_edges = depth_edges(depth, valid)
        frame_dir = ROOT / 'results/samples' / dataset / scene
        frame_dir.mkdir(parents=True, exist_ok=True)
        for count in [100, 500, 2000]:
            selections = {}
            current_records = []
            for strategy in STRATEGIES:
                # Stable identity preserves the existing sample positions after moving files.
                key = f'{args.seed}|{row["sampling_id"]}|{count}|{strategy}'
                derived_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')
                rng = np.random.default_rng(derived_seed)
                points, fallback = select_points(valid, count, strategy, rng, edges)
                selections[strategy] = points
                mask = np.zeros((h, w), dtype=bool)
                mask.flat[points] = True
                sparse = np.zeros((h, w), dtype=np.float32)
                sparse[mask] = depth[mask]
                ys, xs = np.nonzero(mask)
                assert mask.sum() == count and np.all(valid[mask])
                assert np.array_equal(sparse[mask], depth[mask])
                assert np.all(sparse[~mask] == 0)
                target = frame_dir / f'{frame}_{strategy}_{count}.npz'
                np.savez_compressed(target, sparse_depth_m=sparse, mask=mask,
                                    x=xs.astype(np.int32), y=ys.astype(np.int32), depth_m=depth[mask],
                                    depth_definition=np.array(row['depth_definition']),
                                    source_depth=np.array(row['depth']), seed=np.array(args.seed))
                with np.load(target) as saved:
                    assert np.array_equal(saved['sparse_depth_m'], sparse)
                    assert np.array_equal(saved['mask'], mask)
                occupied = np.unique(np.minimum(ys*8//h, 7)*8 + np.minimum(xs*8//w, 7)).size
                current_records.append(dict(dataset=dataset, scene=scene, sequence=row['sequence'], frame=frame, strategy=strategy, points=count,
                    seed=args.seed, valid_pixels=int(valid.sum()), density_valid=count/int(valid.sum()),
                    occupied_cells_of_64=int(occupied), empty_cell_fallback=fallback,
                    sampled_min_m=float(depth[mask].min()), sampled_max_m=float(depth[mask].max()),
                    depth_definition=row['depth_definition'], rgb=row['rgb'], source_depth=row['depth'],
                    output=Path(os.path.relpath(target, output)).as_posix()))
            scores = evaluate(depth, valid, edges, gt_edges, selections)
            for record in current_records:
                record.update(scores[record['strategy']])
            records.extend(current_records)
            if (dataset, scene, count) not in previewed:
                draw_preview(source / row['rgb'], depth, valid, selections,
                             output / 'plots' / f'{dataset}_{scene}_{count}.png', f'{dataset}/{scene}', count)
                previewed.add((dataset, scene, count))
        print(f'Done: {dataset}/{scene}/{frame}', flush=True)
    assert len({r['output'] for r in records}) == len(records), 'Output paths must be unique'
    with (output / 'frames.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_report(records, output)
    from plot_metrics import main as plot_metrics
    plot_metrics(output)
    summary = dict(source_pairs=len(pairs), generated_files=len(records), points=[100,500,2000],
                   strategies=STRATEGIES, seed=args.seed, edge_guided_spatial_fraction=.70,
                   all_counts_and_values_verified=True,
                   scenes_by_dataset={dataset:sorted({r['scene'] for r in records if r['dataset']==dataset}) for dataset in sorted({r['dataset'] for r in records})},
                   aggregation='equal scene weight after averaging frames within each scene',
                   vkitti_saturation_excluded=True,
                   total_npz_mib=round(sum(p.stat().st_size for p in (ROOT/'results/samples').rglob('*.npz'))/1024**2, 2))
    (output / 'info.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
