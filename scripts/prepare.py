"""Validate retained original data, make RGB PNGs and rebuild the short pair list."""
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '.deps'))
import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / 'data'


def main():
    plan = json.loads((ROOT / 'meta/plan.json').read_text(encoding='utf-8'))
    rows = []
    report = {}
    for entry in plan['scenes']:
        dataset, scene = entry['dataset'], entry['scene']
        base = ROOT / dataset / scene
        for frame in entry['frames']:
            if dataset == 'hypersim':
                depth_path = base / 'depth' / f'{frame}.h5'
                with h5py.File(depth_path) as f:
                    depth = f['dataset'][:].astype(np.float32)
                with h5py.File(base / 'hdr' / f'{frame}.h5') as f:
                    color = f['dataset'][:]
                assert color.shape == (*depth.shape, 3)
                color = np.maximum(np.nan_to_num(color, nan=0, posinf=0, neginf=0), 0)
                scale = max(float(np.percentile(color, 99)), 1e-8)
                rgb_path = base / 'rgb' / f'{frame}.png'
                rgb_path.parent.mkdir(exist_ok=True)
                Image.fromarray((np.clip(color/scale, 0, 1)**(1/2.2)*255).astype('uint8')).save(rgb_path)
                definition, meters_per_unit = 'euclidean_range', 1.0
                sampling_id = f'hypersim_subset/{scene}/images/scene_{entry["camera"]}_geometry_hdf5/frame.{frame}.depth_meters.hdf5'
                saturated = np.zeros(depth.shape, dtype=bool)
            else:
                depth_path = base / 'depth' / f'{frame}.png'
                image = Image.open(depth_path)
                assert image.mode in ('I;16', 'I'), 'Expected original 16-bit depth'
                raw = np.asarray(image)
                depth = raw.astype(np.float32) * np.float32(.01)
                saturated = raw == 65535
                rgb_path = base / 'rgb' / f'{frame}.jpg'
                definition, meters_per_unit = 'z_depth', .01
                sampling_id = f'virtual_kitti_2_subset/{scene}/{entry["variation"]}/frames/depth/{entry["camera"]}/depth_{frame}.png'
            valid = np.isfinite(depth) & (depth > 0)
            usable = valid & ~saturated
            assert depth.ndim == 2 and Image.open(rgb_path).size == (depth.shape[1], depth.shape[0])
            assert usable.sum() >= 2000
            rows.append(dict(dataset=dataset, scene=scene, sequence=entry['sequence'], frame=frame, sampling_id=sampling_id,
                rgb=rgb_path.relative_to(ROOT).as_posix(), depth=depth_path.relative_to(ROOT).as_posix(),
                width=depth.shape[1], height=depth.shape[0], valid_fraction=float(valid.mean()),
                usable_fraction=float(usable.mean()), min_m=float(depth[valid].min()),
                max_m=float(depth[valid].max()), depth_definition=definition,
                meters_per_unit=meters_per_unit, saturated_fraction=float(saturated.mean())))
        report.setdefault(dataset, {})[scene] = len(entry['frames'])
    with (ROOT / 'pairs.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    check = dict(pairs=len(rows), scenes=sum(len(v) for v in report.values()), scenes_by_dataset=report,
                 minimum_finite_positive_fraction=min(r['valid_fraction'] for r in rows),
                 all_pairs_decoded_and_dimensions_verified=True)
    (ROOT / 'check.json').write_text(json.dumps(check, indent=2), encoding='utf-8')
    with (ROOT / 'sha256.txt').open('w', encoding='utf-8') as f:
        for path in sorted(p for dataset in ['hypersim', 'vkitti'] for p in (ROOT / dataset).rglob('*')):
            if path.is_file() and path.parent.name in ('rgb', 'depth', 'hdr'):
                f.write(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n')
    print(json.dumps(check, indent=2))


if __name__ == '__main__':
    main()
