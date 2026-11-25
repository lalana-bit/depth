"""Explicit Z-only entry point; never reuse historical radial measurement caches."""
import runtime
import csv, json, hashlib
from pathlib import Path
import h5py
import numpy as np
from PIL import Image


def pairs(subset='all'):
    if subset not in ('original', 'extra', 'all'):
        raise ValueError(subset)
    config = json.loads((runtime.ROOT/'data/z_depth.json').read_text(encoding='utf-8'))
    names = ('original', 'extra') if subset == 'all' else (subset,)
    result = []
    for name in names:
        path = Path(config['manifests'][name])
        if hashlib.sha256(path.read_bytes()).hexdigest() != config['manifest_sha256'][name]:
            raise ValueError('Z manifest changed since conversion; regenerate the Z protocol')
        with path.open(encoding='utf-8-sig') as f:
            result.extend(csv.DictReader(f))
    return result


def load(row):
    if row.get('depth_definition') != 'optical_axis_z':
        raise ValueError('Z loader requires converted Z manifest; radial input rejected')
    path = Path(row['depth'])
    if row['dataset'] == 'hypersim':
        with h5py.File(path) as f:
            if f.attrs.get('depth_definition') != 'optical_axis_z' or f.attrs.get('unit') != 'm':
                raise ValueError('Missing Z geometry/unit attributes')
            gt = f['dataset'][:].astype(np.float32)
        valid = np.isfinite(gt) & (gt > 0)
    elif row['dataset'] == 'vkitti':
        raw = np.asarray(Image.open(path))
        gt = raw.astype(np.float32) * np.float32(.01)
        valid = (raw > 0) & (raw < 65535)
    elif row['dataset'] == 'tartanair':
        gt = np.load(path, allow_pickle=False).astype(np.float32)
        valid = np.isfinite(gt) & (gt > 0) & (gt < 1000)
    else:
        raise ValueError(row['dataset'])
    rgb = np.asarray(Image.open(row['rgb']).convert('RGB'))
    if gt.shape != rgb.shape[:2]:
        raise ValueError('RGB/depth shape mismatch')
    return gt, valid, rgb


def measurements(row, x, y):
    """Reuse coordinates if desired, but always gather fresh Z values from the Z GT."""
    gt, valid, _ = load(row)
    x, y = np.asarray(x, dtype=int), np.asarray(y, dtype=int)
    if not np.all(valid[y, x]):
        raise ValueError('Measurement at invalid GT pixel')
    return gt[y, x].copy()
