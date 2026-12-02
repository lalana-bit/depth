"""Shared Z-depth metrics, deterministic seeds and experiment files."""
import runtime
import csv, hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def write_csv(path, rows):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:raise ValueError('Empty records')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(temp, path)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def identity(row, n, seed):
    return int.from_bytes(hashlib.sha256(f'{row["sampling_id"]}|{n}|{seed}'.encode()).digest()[:4], 'little')


def depth_edges(depth, valid):
    edge = np.zeros(valid.shape, bool)
    for axis in [0,1]:
        a = (slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
        b = (slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
        jumps = valid[a]&valid[b]&(np.abs(depth[a]-depth[b])>.05*np.maximum(np.minimum(depth[a],depth[b]),1e-6))
        edge[a] |= jumps;edge[b] |= jumps
    return binary_dilation(edge,iterations=2)&valid


def scores(pred, gt, valid, excluded, edge):
    selected = valid&~excluded
    truth = gt[selected].astype(float);estimate = pred[selected].astype(float)
    if not len(truth):raise ValueError('Empty held-out region')
    error = np.abs(estimate-truth);boundary = selected&edge
    return dict(eval_pixels=int(selected.sum()),mae_m=float(error.mean()),rmse_m=float(np.sqrt((error**2).mean())),
        absrel_pct=float((error/truth).mean()*100),
        delta1_pct=float((np.maximum(estimate/truth,truth/np.maximum(estimate,1e-6))<1.25).mean()*100),
        edge_mae_m=float(np.abs(pred[boundary].astype(float)-gt[boundary]).mean()) if boundary.any() else float('nan'))


def finite_mean(values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float('nan')


def paired_interval(candidate, baseline, repeats=10000, seed=20261117):
    a=np.asarray(candidate,float);b=np.asarray(baseline,float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or not(np.isfinite(a).all() and np.isfinite(b).all()) or (b<=0).any():
        raise ValueError('Need >=2 matched finite scene means and positive baseline')
    rng=np.random.default_rng(seed);ii=rng.integers(0,len(a),size=(repeats,len(a)))
    changes=100*(a[ii].mean(axis=1)/b[ii].mean(axis=1)-1)
    lo,hi=np.percentile(changes,[2.5,97.5])
    return dict(relative_change_pct=float(100*(a.mean()/b.mean()-1)),ci_low=float(lo),ci_high=float(hi),
        scene_groups=len(a),wins=int((a<b).sum()),ties=int((a==b).sum()))
