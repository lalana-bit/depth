"""Read verified Hypersim pairs and make a repeatable scene-level holdout."""
from collections import defaultdict
import json

import numpy as np

from download_hypersim_train import EXPECTED_FRAMES, EXPECTED_SCENES
from experiment import read_csv, sha
from z_data import load


def open_verified(data):
    manifest = data / 'pairs.csv'
    verification = data / 'verification.json'
    complete = data / 'complete.json'
    if not all(path.is_file() for path in (manifest, complete, verification)):
        raise ValueError(f'Hypersim download and full verification are still required in {data}')
    status = json.loads(verification.read_text(encoding='utf-8-sig'))
    if status.get('stage') != 'verified':
        raise ValueError(f'Hypersim must pass full verification before training (stage: {status.get("stage")})')
    plan = json.loads(complete.read_text(encoding='utf-8-sig'))
    digest = sha(manifest)
    if plan.get('manifest_sha256') != digest or plan.get('frames') != EXPECTED_FRAMES:
        raise ValueError('Verified Hypersim manifest differs from complete.json')
    rows = read_csv(manifest)
    unique = {(row['scene'], row['sequence'], row['frame']) for row in rows}
    if len(rows) != EXPECTED_FRAMES or len(unique) != len(rows) or len({key[0] for key in unique}) != EXPECTED_SCENES:
        raise ValueError('Expected all 59,543 unique train pairs in 365 Hypersim scenes')
    for row in rows:
        if (row['dataset'], row['subset'], row['depth_definition'], row['meters_per_unit']) != (
                'hypersim', 'train', 'optical_axis_z', '1'):
            raise ValueError(f'Unexpected Hypersim row: {row["sampling_id"]}')
    return rows, digest


def split_scenes(rows, seed, val_frames_per_scene):
    groups = defaultdict(list)
    for row in rows:
        groups[row['scene']].append(row)
    scenes = sorted(groups)
    if len(scenes) < 2 or val_frames_per_scene < 1:
        raise ValueError('At least two scenes and a positive validation budget are required')
    validation_ids = set(np.random.default_rng(seed).choice(
        scenes, size=max(1, round(.05 * len(scenes))), replace=False).tolist())
    training, validation = [], []
    for scene in scenes:
        scene_rows = sorted(groups[scene], key=lambda row: (row['sequence'], row['frame']))
        if scene in validation_ids:
            indices = np.linspace(0, len(scene_rows) - 1, min(val_frames_per_scene, len(scene_rows)), dtype=int)
            validation.extend(scene_rows[index] for index in indices)
        else:
            training.extend(scene_rows)
    return training, validation


def frame(data, row):
    absolute = dict(row)
    scene, sequence, index = (row[key] for key in ('scene', 'sequence', 'frame'))
    if not all(value.isalnum() for value in (scene.replace('_', ''), sequence.replace('_', ''), index)):
        raise ValueError(f'Invalid Hypersim identity: {row["sampling_id"]}')
    for field, suffix in (('rgb', 'png'), ('depth', 'h5')):
        expected = f'train/{scene}/{sequence}_{index}.{suffix}'
        if row[field] != expected:
            raise ValueError(f'Unexpected Hypersim {field} path: {row[field]}')
        absolute[field] = data / expected
    gt, valid, rgb = load(absolute)
    if gt.shape != (int(row['height']), int(row['width'])):
        raise ValueError(f'RGB/Z dimensions differ from manifest: {row["sampling_id"]}')
    return gt, valid, rgb


def first_downloaded_pair(data):
    for manifest in sorted((data / 'train').glob('*/pairs.csv')):
        rows = read_csv(manifest)
        if rows:
            return rows[0]
    raise ValueError(f'No downloaded Hypersim pairs available for a smoke check in {data}')
