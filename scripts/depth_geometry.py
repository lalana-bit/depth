"""Hypersim radial metres -> positive optical-axis Z metres, using official rays."""
import runtime
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np

CAMERAS = runtime.ROOT / 'data/meta/geometry/metadata_camera_parameters.csv'


@lru_cache(maxsize=1)
def cameras():
    with CAMERAS.open(encoding='utf-8-sig') as f:
        return {r['scene_name']: r for r in csv.DictReader(f)}


def matrices(scene):
    row = cameras()[scene]
    ray = np.array([[float(row[f'M_cam_from_uv_{i}{j}']) for j in range(3)] for i in range(3)])
    proj = np.array([[float(row[f'M_proj_{i}{j}']) for j in range(4)] for i in range(4)])
    shape = (int(float(row['settings_output_img_height'])), int(float(row['settings_output_img_width'])))
    return ray, proj, shape


def pixel_rays(ray_matrix, shape):
    """Official notebook: pixel centres, NDC u right / v up, camera looks -Z."""
    h, w = shape
    u = 2 * (np.arange(w, dtype=np.float64) + .5) / w - 1
    v = 1 - 2 * (np.arange(h, dtype=np.float64) + .5) / h
    uu, vv = np.meshgrid(u, v)
    return np.stack((uu, vv, np.ones_like(uu)), axis=-1) @ np.asarray(ray_matrix).T


def z_factor(ray_matrix, shape):
    q = pixel_rays(ray_matrix, shape)
    factor = -q[..., 2] / np.linalg.norm(q, axis=-1)
    if not np.all(np.isfinite(factor) & (factor > 0) & (factor <= 1)):
        raise ValueError('Invalid or non-forward camera rays')
    return factor


def radial_to_z(radial, ray_matrix):
    """Keep NaN/Inf/zero/negative invalid values unchanged; valid depths are float32."""
    radial = np.asarray(radial)
    if radial.ndim != 2:
        raise ValueError('Expected H x W depth')
    valid = np.isfinite(radial) & (radial > 0)
    out = radial.astype(np.float32, copy=True)
    factor = z_factor(ray_matrix, radial.shape)
    out[valid] = (radial[valid].astype(np.float64) * factor[valid]).astype(np.float32)
    return out, valid


def scene_radial_to_z(radial, scene):
    ray, _, shape = matrices(scene)
    if tuple(radial.shape) != shape:
        raise ValueError(f'{scene}: expected native resolution {shape}, got {radial.shape}; convert before resizing')
    return radial_to_z(radial, ray)


def reprojection_error(ray, proj, shape):
    """Independent official projection matrix must return the original pixel centres."""
    h, w = shape
    yy, xx = np.meshgrid(np.linspace(0, h-1, 9).astype(int), np.linspace(0, w-1, 11).astype(int), indexing='ij')
    uv = np.stack((2*(xx+.5)/w-1, 1-2*(yy+.5)/h, np.ones_like(xx)), axis=-1)
    q = uv @ ray.T
    clip = np.concatenate((q, np.ones(q.shape[:-1]+(1,))), axis=-1) @ proj.T
    ndc = clip[..., :2] / clip[..., 3:4]
    pixels = np.stack(((ndc[..., 0]+1)*w/2-.5, (1-ndc[..., 1])*h/2-.5), axis=-1)
    return float(np.max(np.abs(pixels - np.stack((xx, yy), axis=-1))))
