"""Try a fixed blend of DA value and depth rank in the existing one-shot sampler."""
import runtime
import argparse
import hashlib
import json
import time

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata

import z_data
from experiment import (ROOT, OUT, STORE, aggregate, depth_edges, dump, identity,
                        relative, save_bundle, scores, sha)
from priorda_adapter import OfficialPriorDA
from report import representatives
from sampling import COUNTS, clustered, normalize


OUTPUT = ROOT/'results/rank_sampling'
METHODS = ('depth_cluster', 'hybrid_rank')


def blended_prior(prior, valid):
    """Preserve half the original DA feature and mix in its within-image midrank."""
    ranks = np.zeros(prior.shape, dtype=np.float64)
    ranks[valid] = rankdata(prior[valid], method='average')
    return .5 * (normalize(prior, valid) + normalize(ranks, valid))


def input_hash(mono, flat, values):
    y, x = np.divmod(flat, mono.shape[1])
    digest = hashlib.sha256(mono.tobytes())
    for array in (x, y, values):
        digest.update(array.tobytes())
    return digest.hexdigest()


def prepare_protocol(rows, output):
    baseline_path = OUT/'protocol.json'
    source_hash = sha(baseline_path)
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    audit = json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
    if not audit['complete'] or audit['protocol_sha256'] != source_hash:
        raise ValueError('Expected audited Z-depth baselines')
    for path, digest in baseline['protected'].items():
        if sha(path) != digest:
            raise ValueError(f'Baseline dependency changed: {path}')
    protocol = dict(
        name='One-shot rank/value blend for DA-guided K-means', source_protocol_sha256=source_hash,
        code_sha256=sha(__file__), frames=[r['sampling_id'] for r in rows], budgets=COUNTS,
        methods=list(METHODS), weight=1., seed=42,
        new_feature='Half original DA relative inverse-depth feature, half within-image empirical midrank. Both terms use existing per-image eligible P1/P99 normalization. The same clustering function accepts the blended feature and performs its normal normalization.',
        matching='Same Z GT validity mask, candidate seed, 20000 maximum pool, K-means++ restarts, alpha=1, and PriorDA with original DA input. Baseline predictions loaded and hash-checked.',
        holdout='Per-frame, per-budget eligible pixels excluding union of the two measured sets.',
        diagnostics='Far stratum is Z >= eligible-frame P75; near samples Z <= P25. Eval far depth metrics use the same matched holdout. P90 spatial distance is in pixels on a fixed stride-8 eligible grid.',
        scope='Previously used extra scenes only; fixed 50/50 blend; GT Z values accessed for measurement at chosen points and evaluation.',
    )
    path = output/'protocol.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Existing rank-sampling protocol differs')
    else:
        dump(path, protocol)
    return sha(path), source_hash


def process_frame(row, model, source_hash, keep_example):
    gt, valid, rgb = z_data.load(row)
    relative_path = relative(row)
    with np.load(STORE/'mono'/relative_path, allow_pickle=False) as guide:
        mono = guide['prediction']
    start = time.perf_counter()
    mixed = blended_prior(mono, valid)
    feature_seconds = time.perf_counter() - start
    edges = depth_edges(gt, valid)
    near, far = np.percentile(gt[valid], [25, 75])
    y, x = np.nonzero(valid[::8, ::8])
    query = np.column_stack((y*8, x*8))
    example = dict(rgb=rgb, gt=gt, valid=valid, mono=mono,
                   transformed=normalize(mixed, valid).astype(np.float32)) if keep_example else None
    records = []
    with np.load(STORE/'eval'/relative_path, allow_pickle=False) as cached:
        meta = json.loads(str(cached['metadata_json']))
        if (meta['protocol_sha256'] != source_hash or meta['gt_sha256'] != sha(row['depth'])
                or meta['rgb_sha256'] != sha(row['rgb'])
                or meta['mono_sha256'] != hashlib.sha256(mono.tobytes()).hexdigest()):
            raise ValueError(f'Source mismatch on {row["sampling_id"]}')
        baselines = {int(r['points']): r for r in meta['records'] if r['method'] == 'depth_cluster'}
        for n in COUNTS:
            baseline = baselines[n]
            prefix = baseline['sample_key']
            base_flat = cached[prefix+'_y']*gt.shape[1] + cached[prefix+'_x']
            base_values = cached[prefix+'_z_m']
            base_prediction = cached[baseline['raw_key']]
            np.testing.assert_array_equal(base_values, gt.flat[base_flat])
            assert input_hash(mono, base_flat, base_values) == baseline['input_sha256']
            assert hashlib.sha256(base_prediction.tobytes()).hexdigest() == baseline['prediction_sha256']

            seed = identity(row, n, 42)
            start = time.perf_counter()
            flat, _ = clustered(mixed, valid, n, seed=seed, depth_weight=1.)
            sampling_seconds = time.perf_counter()-start + feature_seconds
            values = gt.flat[flat]
            yy, xx = np.divmod(flat, gt.shape[1])
            predictions, stage_times = model.infer(rgb, xx, yy, values, mono, seed)
            prediction = predictions['priorda_full']
            assert prediction.shape == gt.shape and prediction.dtype == np.float32
            assert np.isfinite(prediction).all() and (prediction >= 0).all()

            excluded = np.zeros(gt.shape, dtype=bool)
            for selected in (flat, base_flat):
                assert selected.size == np.unique(selected).size == n and valid.flat[selected].all()
                excluded.flat[selected] = True
            far_holdout = valid & ~excluded & (gt >= far)
            if example is not None:
                example[f'excluded_{n}'] = excluded
            methods = (
                ('depth_cluster', base_flat, base_values, base_prediction,
                 float(baseline['seconds']), float(baseline['sampling_seconds'])),
                ('hybrid_rank', flat, values, prediction, sum(stage_times.values()), sampling_seconds),
            )
            for method, selected, measured, depth, seconds, choose_seconds in methods:
                distance = cKDTree(np.column_stack(np.divmod(selected, gt.shape[1]))).query(query)[0]
                error = np.abs(depth[far_holdout].astype(np.float64)-gt[far_holdout])
                record = {k: row[k] for k in ('subset','dataset','scene','sequence','frame')}
                record.update(
                    method=method, points=n, seed=42, weight=1., seconds=seconds,
                    sampling_seconds=choose_seconds, far_absrel_pct=float((error/gt[far_holdout]).mean()*100),
                    far_rmse_m=float(np.sqrt((error**2).mean())),
                    sample_near_fraction=float((measured<=near).mean()),
                    sample_far_fraction=float((measured>=far).mean()), coverage_p90=float(np.percentile(distance, 90)),
                    input_sha256=input_hash(mono, selected, measured),
                    prediction_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
                    **scores(depth, gt, valid, excluded, edges),
                )
                records.append(dict(record=record, flat=selected.tolist(), z_m=measured.tolist()))
                if example is not None:
                    example[f'sample_{method}_{n}'] = selected
                    example[f'pred_{method}_{n}'] = depth
    return records, example


def merge(rows, output, protocol_hash):
    records = []
    for row in rows:
        receipt_path = output/'cache/frames'/relative(row).with_suffix('.json')
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        assert receipt['protocol_sha256'] == protocol_hash
        gt, valid, _ = z_data.load(row)
        with np.load(STORE/'mono'/relative(row), allow_pickle=False) as guide:
            mono = guide['prediction']
        cases = {(r['record']['points'], r['record']['method']): r for r in receipt['cases']}
        assert len(receipt['cases']) == len(cases) == len(COUNTS)*len(METHODS)
        for n in COUNTS:
            excluded = np.zeros(gt.shape, dtype=bool)
            for method in METHODS:
                case = cases[n,method]
                flat = np.asarray(case['flat'], dtype=np.int64)
                values = np.asarray(case['z_m'], dtype=np.float32)
                assert len(np.unique(flat)) == n and flat.size == n and valid.flat[flat].all()
                np.testing.assert_array_equal(values, gt.flat[flat])
                assert input_hash(mono,flat,values) == case['record']['input_sha256']
                excluded.flat[flat] = True
            count = int((valid & ~excluded).sum())
            for method in METHODS:
                record = cases[n,method]['record']
                assert record['eval_pixels'] == count
                records.append(record)
    aggregate(records, output)
    dump(output/'run.json',dict(complete=True, frames=len(rows),
         scenes=len({(row['dataset'],row['scene']) for row in rows}), budgets=COUNTS, cases=len(records),
         fresh_predictions=len(rows)*len(COUNTS), cached_predictions=len(rows)*len(COUNTS),
         protocol_sha256=protocol_hash))
    dump(output/'audit.json',dict(complete=True, frames=len(rows), cases=len(records),
         verified_sparse_budgets_and_z=True, input_hashes_verified=True, matched_holdouts_verified=True,
         baseline_prediction_hashes_checked_during_scoring=True, protocol_sha256=protocol_hash))
    print(f'Complete: {len(rows)} paired frames and {len(records)} verified cases.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--merge', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error('Expected 0 <= shard < shards')
    torch.set_num_threads(2)
    rows = z_data.pairs('extra')
    examples = representatives(rows)
    example_ids = {row['sampling_id'] for row in examples}
    output = OUTPUT
    if args.smoke:
        output = output/'cache/smoke'
        rows = examples[:1]
    protocol_hash, source_hash = prepare_protocol(rows, output)
    if not args.merge:
        model = None
        work = rows[args.shard::args.shards]
        for i, row in enumerate(work, 1):
            receipt = output/'cache/frames'/relative(row).with_suffix('.json')
            if receipt.exists():
                assert json.loads(receipt.read_text(encoding='utf-8'))['protocol_sha256'] == protocol_hash
                continue
            if model is None:
                model = OfficialPriorDA()
            records, example = process_frame(row, model, source_hash, row['sampling_id'] in example_ids)
            if example is not None:
                name = f"{row['dataset']}_{row['scene']}_{row['frame']}.npz"
                save_bundle(output/'examples'/name, example)
            dump(receipt, dict(protocol_sha256=protocol_hash, cases=records))
            print(f'Rank sampling {args.shard+1}/{args.shards}: {i}/{len(work)} {row["scene"]} {row["frame"]}', flush=True)
        if args.shards > 1:
            return
    merge(rows, output, protocol_hash)


if __name__ == '__main__':
    main()
