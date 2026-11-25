"""Convert all local Hypersim frames without touching raw data or old experiments."""
import runtime
import argparse, csv, hashlib, json, os
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from depth_geometry import CAMERAS, matrices, scene_radial_to_z, z_factor, reprojection_error

ROOT = runtime.ROOT
SOURCES = {
    'calibration': 'https://raw.githubusercontent.com/apple-aiml-research/ml-hypersim/main/contrib/mikeroberts3000/metadata_camera_parameters.csv',
    'rays': 'https://github.com/apple-aiml-research/ml-hypersim/blob/main/contrib/mikeroberts3000/jupyter/01_casting_rays_that_match_hypersim_images.ipynb',
    'priorda': 'https://github.com/SpatialVision/Prior-Depth-Anything/blob/main/enhance_depth.py',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def preview(records, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen = []
    for scene in ['ai_001_001', 'ai_024_001', 'ai_035_004', 'ai_047_003']:
        chosen.append(next(r for r in records if r['scene'] == scene))
    fig, axes = plt.subplots(len(chosen), 4, figsize=(16, 12), constrained_layout=True)
    for ax, row in zip(axes, chosen):
        with h5py.File(row['source_depth']) as f:
            radial = f['dataset'][:].astype(float)
        with h5py.File(row['depth']) as f:
            z = f['dataset'][:].astype(float)
        valid = np.isfinite(z) & (z > 0)
        hi = np.percentile(radial[valid], 99)
        ax[0].imshow(Image.open(row['rgb']))
        ax[0].set_title(f"RGB: {row['scene']} / {row['frame']}")
        for a, depth, title in zip(ax[1:3], [radial, z], ['Original radial distance r (m)', 'Converted optical-axis Z (m)']):
            im = a.imshow(np.ma.masked_where(~valid, depth), cmap='turbo', vmin=0, vmax=hi)
            a.set_title(title + '\nShared scale; display capped at r P99')
            fig.colorbar(im, ax=a, shrink=.7)
        diff = radial-z
        im = ax[3].imshow(np.ma.masked_where(~valid, diff), cmap='magma', vmin=0, vmax=np.percentile(diff[valid], 99))
        ax[3].set_title('r minus Z (m)\nGeometric conversion, not reconstruction')
        fig.colorbar(im, ax=ax[3], shrink=.7)
        for a in ax:
            a.axis('off')
    fig.savefig(target, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extra-root', type=Path, default=Path('E:/sth_interesting/depth_extra'))
    parser.add_argument('--out', type=Path, default=Path('E:/sth_interesting/depth_extra/z_depth'))
    args = parser.parse_args()
    groups = {}
    for name, manifest, base in [('original', ROOT/'data/pairs.csv', ROOT/'data'), ('extra', args.extra_root/'pairs.csv', args.extra_root)]:
        with manifest.open(encoding='utf-8-sig') as f:
            groups[name] = (list(csv.DictReader(f)), base.resolve(), manifest)
    scenes = sorted({row['scene'] for rows, _, _ in groups.values() for row in rows if row['dataset']=='hypersim'})
    camera_records = {}
    for scene in scenes:
        ray, proj, shape = matrices(scene)
        error = reprojection_error(ray, proj, shape)
        if error > 1e-8:
            raise ValueError(f'{scene}: official ray/projection mismatch {error}')
        factor = z_factor(ray, shape)
        camera_records[scene] = dict(shape=shape, M_cam_from_uv=ray.tolist(), M_proj=proj.tolist(),
            reprojection_max_error_px=error, z_over_r_min=float(factor.min()), z_over_r_max=float(factor.max()),
            z_over_r_mean=float(factor.mean()))
    args.out.mkdir(parents=True, exist_ok=True)
    calibration_sha = sha(CAMERAS)
    manifest_paths, manifest_sources, audit, converted = {}, {}, [], []
    for name, (rows, base, manifest) in groups.items():
        manifest_sources[name] = dict(path=str(manifest.resolve()), sha256=sha(manifest))
        normalized = []
        for row in rows:
            row = dict(row)
            source = (base/row['depth']).resolve()
            row.update(source_depth=str(source), rgb=str((base/row['rgb']).resolve()),
                       subset=name, source_depth_definition=row.get('depth_definition', ''),
                       source_meters_per_unit=row.get('meters_per_unit', ''))
            if row['dataset'] == 'hypersim':
                source_hash = sha(source)
                with h5py.File(source) as f:
                    radial = f['dataset'][:].astype(np.float32)
                z, valid = scene_radial_to_z(radial, row['scene'])
                ray, _, _ = matrices(row['scene'])
                factor = z_factor(ray, z.shape)
                back = z[valid].astype(float)/factor[valid]
                relative_error = float(np.max(np.abs(back-radial[valid])/radial[valid]))
                if relative_error > 1e-6:
                    raise ValueError('Radial/Z roundtrip failed')
                dest = args.out/name/row['scene']/row['sequence'].split('/')[-1]/(row['frame']+'.h5')
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_suffix('.tmp')
                with h5py.File(temp, 'w') as f:
                    f.create_dataset('dataset', data=z, compression='gzip', compression_opts=4, shuffle=True)
                    f.attrs.update(depth_definition='optical_axis_z', unit='m', scene=row['scene'],
                        camera=row['sequence'].split('/')[-1], source_depth_sha256=source_hash,
                        calibration_sha256=calibration_sha,
                        conversion='Z = radial_meters * (-q_z) / norm(q); q = M_cam_from_uv @ [u_ndc,v_ndc,1]',
                        pixel_convention='pixel centres; NDC u right, v up; native camera forward -Z')
                    f.attrs['M_cam_from_uv'] = ray
                os.replace(temp, dest)
                # Validate persisted bytes, mask, provenance, and original source identity.
                with h5py.File(dest) as f:
                    saved = f['dataset'][:]
                    np.testing.assert_array_equal(saved, z)
                    assert f.attrs['source_depth_sha256'] == source_hash
                assert np.array_equal(np.isfinite(saved)&(saved>0), valid)
                assert sha(source) == source_hash
                assert np.all(z[valid] <= radial[valid])
                row.update(depth=str(dest.resolve()), depth_sha256=sha(dest), source_depth_sha256=source_hash,
                           min_m=float(z[valid].min()), max_m=float(z[valid].max()), median_m=float(np.median(z[valid])))
                audit.append(dict(subset=name, scene=row['scene'], frame=row['frame'],
                    source=str(source), output=str(dest.resolve()), source_sha256=source_hash,
                    output_sha256=row['depth_sha256'], valid_pixels=int(valid.sum()),
                    roundtrip_max_relative_error=relative_error,
                    mean_reduction_pct=float(100*(1-factor[valid]).mean()),
                    max_difference_m=float((radial[valid]-z[valid]).max()), source_unchanged=True,
                    persisted_equal=True, valid_mask_unchanged=True))
                converted.append(row)
                if len(converted)%20 == 0:
                    print(f'Converted and checked {len(converted)}/220', flush=True)
            else:
                row['depth'] = str(source)
            row['depth_definition'] = 'optical_axis_z'
            # This denotes the stored value -> metre scale, not the load() output unit.
            row['meters_per_unit'] = .01 if row['dataset']=='vkitti' else 1.0
            normalized.append(row)
        target = args.out/f'{name}_pairs_z.csv'
        write_csv(target, normalized)
        manifest_paths[name] = str(target.resolve())
    report_dir = ROOT/'results/depth_geometry'
    report_dir.mkdir(parents=True, exist_ok=True)
    write_csv(report_dir/'conversion_audit.csv', audit)
    result = dict(protocol='optical_axis_z_m_v1', converted_frames=len(audit), calibrated_scenes=len(scenes),
        frames_by_subset={k: sum(a['subset']==k for a in audit) for k in groups},
        calibration_sha256=calibration_sha, calibration_path=str(CAMERAS), sources=SOURCES,
        source_manifests=manifest_sources, cameras=camera_records, manifests=manifest_paths,
        manifest_sha256={k:sha(v) for k,v in manifest_paths.items()},
        maximum_roundtrip_relative_error=max(a['roundtrip_max_relative_error'] for a in audit),
        maximum_reprojection_error_px=max(a['reprojection_max_error_px'] for a in camera_records.values()),
        mean_reduction_pct_frame_weighted=float(np.mean([a['mean_reduction_pct'] for a in audit])),
        maximum_difference_m=max(a['max_difference_m'] for a in audit),
        original_files_unchanged=all(a['source_unchanged'] for a in audit),
        all_valid_masks_unchanged=all(a['valid_mask_unchanged'] for a in audit),
        reconstruction_status='This converter performs no model inference; current Z reconstruction status is recorded in results/main/audit.json')
    (report_dir/'audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (ROOT/'data/z_depth.json').write_text(json.dumps(dict(root=str(args.out.resolve()), manifests=manifest_paths,
        protocol=result['protocol'], manifest_sha256=result['manifest_sha256']), indent=2), encoding='utf-8')
    import z_data
    from collections import Counter
    checked = Counter()
    for row in z_data.pairs():
        gt, valid, rgb = z_data.load(row)
        assert gt.dtype == np.float32 and gt.shape == valid.shape == rgb.shape[:2]
        yy, xx = np.nonzero(valid)
        ii = np.linspace(0, len(xx)-1, 20).astype(int)
        np.testing.assert_array_equal(z_data.measurements(row, xx[ii], yy[ii]), gt[yy[ii], xx[ii]])
        checked[row['dataset']] += 1
    result['loader_check'] = dict(pairs=sum(checked.values()), by_dataset=dict(checked),
        fresh_measurements_per_pair=20, passed=True)
    (report_dir/'audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    preview(converted, report_dir/'conversion_comparison.png')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cameras','source_manifests')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
