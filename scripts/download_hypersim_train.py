"""Download every public Hypersim v1 train RGB/depth pair from the official ZIPs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import io
import json
from pathlib import Path
from shutil import disk_usage
import threading
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import runtime
import h5py
import numpy as np
from PIL import Image
import requests

from depth_geometry import CAMERAS, matrices, reprojection_error, z_factor
from experiment import dump, sha
from prepare_lora_data import ARCHIVE, DATA, SPLIT_URL, RemoteArchive, read_rows, write_rows


DESTINATION = Path('E:/sth_interesting/hypersim_train')
EXPECTED_FRAMES = 59543
EXPECTED_SCENES = 365
MIN_FREE = 20 * (1 << 30)
TONEMAP_SOURCE = ('https://github.com/apple-aiml-research/ml-hypersim/blob/main/'
                  'code/python/tools/scene_generate_images_tonemap.py')


def metadata(split_file):
    selected = defaultdict(list)
    for row in read_rows(split_file):
        if row['included_in_public_release']=='True' and row['split_partition_name']=='train':
            selected[row['scene_name']].append((row['camera_name'], f'{int(row["frame_id"]):04d}'))
    if len(selected)!=EXPECTED_SCENES or sum(map(len,selected.values()))!=EXPECTED_FRAMES:
        raise ValueError('Unexpected official public training split size')
    for scene, frames in sorted(selected.items()):
        if len(set(frames)) != len(frames):
            raise ValueError(f'Duplicate camera/frame identity: {scene}')
        yield scene, sorted(frames)


def members(index, camera, frame):
    key = f'frame.{frame}'
    return (
        index[f'scene_{camera}_final_hdf5/{key}.color.hdf5'],
        index[f'scene_{camera}_geometry_hdf5/{key}.depth_meters.hdf5'],
        index[f'scene_{camera}_geometry_hdf5/{key}.render_entity_id.hdf5'],
    )


def archive_member(archive, reader, info, stop):
    # The next local header (or start of the central directory) bounds this member.
    start = info.header_offset
    size = stop-start
    if not info.compress_size <= size <= info.compress_size + 256*1024:
        raise ValueError(f'Unexpected member bounds: {info.filename}')
    payload, headers = reader.fetch(f'{start}-{stop-1}')
    if headers['Content-Range'] != f'bytes {start}-{stop-1}/{reader.size}' or len(payload) != size:
        raise ValueError(f'Incorrect range for {info.filename}')
    reader.cached_at, reader.cached = start, payload
    # zipfile checks local header metadata, decompression and CRC-32 here.
    return archive.read(info)


def array(payload):
    with h5py.File(io.BytesIO(payload),'r') as file:
        return file['dataset'][:]


def tonemap(rgb, entity):
    """Apply the official exposure/CCIR601/gamma recipe and save as 8-bit RGB."""
    color = np.nan_to_num(rgb.astype(np.float32),nan=0,posinf=0,neginf=0)
    pixels = entity != -1
    scale = 1.
    if pixels.any():
        luma = color @ np.array([.3,.59,.11],dtype=np.float32)
        reference = float(np.percentile(luma[pixels],90))
        scale = .8**2.2/reference if reference >= .0001 else 0.
    corrected = np.clip(np.power(np.maximum(color*scale,0),1/2.2),0,1)
    return np.rint(corrected*255).astype(np.uint8)


def save_pair(folder, camera, frame, color, depth, attributes):
    rgb = folder/f'{camera}_{frame}.png'
    z = folder/f'{camera}_{frame}.h5'
    with io.BytesIO() as buffer:
        Image.fromarray(color).save(buffer,format='PNG',compress_level=1)
        png = buffer.getvalue()
    rgb_temp = rgb.with_suffix('.png.part')
    z_temp = z.with_suffix('.h5.part')
    rgb_temp.write_bytes(png)
    with h5py.File(z_temp,'w') as file:
        file.create_dataset('dataset', data=depth, compression='gzip',compression_opts=1,shuffle=True)
        file.attrs.update(attributes)
    rgb_temp.replace(rgb)
    z_temp.replace(z)
    return rgb,z,sha256(png).hexdigest(),sha(z)


def saved_rows(manifest, root, scene, expected, verify=False):
    rows = read_rows(manifest) if manifest.is_file() else []
    found = {(r['sequence'],r['frame']) for r in rows}
    if not found <= expected or len(found)!=len(rows):
        raise ValueError(f'Unexpected identities in {manifest}')
    for row in rows:
        cam, frame = row['sequence'], row['frame']
        if row['scene'] != scene or row['depth_definition'] != 'optical_axis_z':
            raise ValueError(f'Unexpected identity or depth definition in {manifest}')
        for field,suffix in (('rgb','png'),('depth','h5')):
            path = root/row[field]
            intended = manifest.parent/f'{cam}_{frame}.{suffix}'
            if path != intended or not path.is_file() or path.stat().st_size != int(row[field+'_bytes']):
                raise ValueError(f'Saved {field} is missing or differs: {path}')
            if verify and sha(path) != row[field+'_sha256']:
                raise ValueError(f'Saved checksum does not match: {path}')
    return rows, found


def run_scene(root, scene, frames, stop):
    folder = root/'train'/scene
    manifest = folder/'pairs.csv'
    existing, found = saved_rows(manifest,root,scene,set(frames))
    pending = [(camera,frame) for camera,frame in frames if (camera,frame) not in found]
    if not pending or stop.is_set():
        return existing
    folder.mkdir(parents=True,exist_ok=True)
    url = f'{ARCHIVE}{scene}.zip'
    ray, proj, shape = matrices(scene)
    if reprojection_error(ray,proj,shape)>1e-8:
        raise ValueError(f'Invalid camera calibration: {scene}')
    factor = z_factor(ray,shape)
    saved = list(existing)
    try:
        with requests.Session() as session:
            reader = RemoteArchive(session,url)
            with ZipFile(reader) as archive:
                ordered = sorted(archive.infolist(),key=lambda info:info.header_offset)
                starts = [info.header_offset for info in ordered]
                limits = dict(zip(starts,starts[1:]+[archive.start_dir]))
                index = {key.split('/images/',1)[1]:info for info in ordered
                         if '/images/' in (key := info.filename)}
                for n,(camera,frame) in enumerate(pending,1):
                    if stop.is_set():
                        break
                    if disk_usage(root).free < MIN_FREE:
                        stop.set()
                        raise OSError('The destination drive has less than 20 GiB free')
                    inputs = members(index,camera,frame)
                    rgb_hdr,range_m,entity = (array(archive_member(archive,reader,info,limits[info.header_offset]))
                                              for info in inputs)
                    if rgb_hdr.shape!=(*shape,3) or range_m.shape!=shape or entity.shape!=shape:
                        raise ValueError(f'Unaligned RGB/depth: {scene}, {camera}, {frame}')
                    valid = np.isfinite(range_m) & (range_m > 0)
                    z = np.zeros(shape,dtype=np.float32)
                    z[valid] = range_m[valid]*factor[valid]
                    if valid.any() and np.max(np.abs(z[valid]/factor[valid]/range_m[valid]-1)) > 1e-6:
                        raise ValueError(f'Z conversion verification failed: {scene}, {camera}, {frame}')
                    rgb = tonemap(rgb_hdr,entity)
                    rgb_path,z_path,rgb_hash,z_hash = save_pair(
                        folder,camera,frame,rgb,z,
                        dict(depth_definition='optical_axis_z',unit='m',source=inputs[1].filename),
                    )
                    saved.append(dict(
                        dataset='hypersim',subset='train',scene=scene,sequence=camera,frame=frame,
                        sampling_id=f'hypersim/official_train/{scene}/{camera}/{frame}',
                        rgb=rgb_path.relative_to(root).as_posix(),depth=z_path.relative_to(root).as_posix(),
                        width=shape[1],height=shape[0],depth_definition='optical_axis_z',meters_per_unit=1,
                        valid_fraction=float(valid.mean()),source=url,source_rgb_member=inputs[0].filename,
                        source_depth_member=inputs[1].filename,source_entity_member=inputs[2].filename,
                        rgb_zip_crc32=f'{inputs[0].CRC:08x}',depth_zip_crc32=f'{inputs[1].CRC:08x}',
                        rgb_sha256=rgb_hash,depth_sha256=z_hash,
                        rgb_bytes=rgb_path.stat().st_size,depth_bytes=z_path.stat().st_size,
                        source_compressed_bytes=sum(info.compress_size for info in inputs),
                    ))
                    if n%8==0:
                        write_rows(manifest,saved)
    finally:
        if len(saved)>len(existing):
            write_rows(manifest,saved)
    return saved


def collect(root, scenes, verify=False):
    rows = []
    completed = 0
    for scene,frames in scenes:
        part,found = saved_rows(root/'train'/scene/'pairs.csv',root,scene,set(frames),verify)
        rows.extend(part)
        if len(found)==len(frames):
            completed += 1
    return rows,completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DESTINATION)
    parser.add_argument('--split-csv',type=Path,default=DATA/'official_split.csv')
    parser.add_argument('--workers',type=int,default=32)
    parser.add_argument('--max-scenes',type=int)
    parser.add_argument('--defer-scene',action='append',default=[],help='Skip scenes being handled by another run')
    parser.add_argument('--verify',action='store_true',help='Read and verify every saved file hash')
    args = parser.parse_args()
    if args.workers < 1 or (args.max_scenes is not None and args.max_scenes < 1):
        parser.error('Counts must be positive')
    root = args.data.resolve()
    root.mkdir(parents=True,exist_ok=True)
    source = root/'plan.json'
    plan = dict(dataset='Hypersim v1 official public train',frames=EXPECTED_FRAMES,scenes=EXPECTED_SCENES,
                split_url=SPLIT_URL,split_sha256=sha(args.split_csv),calibration_sha256=sha(CAMERAS),
                archive_base=ARCHIVE,rgb='HDR .color.hdf5 → official tone mapping → lossless RGB PNG',
                tone_mapping_reference=TONEMAP_SOURCE,depth='float32 optical-axis Z in metres, invalid=0')
    if source.is_file() and json.loads(source.read_text(encoding='utf-8'))!=plan:
        raise ValueError(f'Existing download plan has different inputs: {source}')
    if not source.is_file():
        dump(source,plan)
    scenes = list(metadata(args.split_csv))
    expected_scene_frames = {scene:len(frames) for scene,frames in scenes}
    if not set(args.defer_scene) <= expected_scene_frames.keys():
        parser.error('Each deferred scene must be in the official training split')
    found,count = collect(root,scenes,verify=args.verify)
    if args.verify and len(found)!=EXPECTED_FRAMES:
        raise ValueError(f'Only {len(found)}/{EXPECTED_FRAMES} pairs are available')
    completed_counts = {scene:0 for scene,_ in scenes}
    for row in found:
        completed_counts[row['scene']] += 1
    start = perf_counter()
    completed_frames = len(found)
    source_bytes = sum(int(r['source_compressed_bytes']) for r in found)
    output_bytes = sum(int(r['rgb_bytes'])+int(r['depth_bytes']) for r in found)
    errors = {}
    print(f'Official train: {EXPECTED_FRAMES:,} pairs in {EXPECTED_SCENES} scenes. Existing {completed_frames:,}.',flush=True)
    stop = threading.Event()
    pending = [(scene,frames) for scene,frames in scenes
               if completed_counts[scene]!=len(frames) and scene not in args.defer_scene]
    if args.max_scenes:
        pending = pending[:args.max_scenes]
    progress = root/('pilot_progress.json' if args.max_scenes else 'download_progress.json')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_scene,root,scene,frames,stop):scene for scene,frames in pending}
        for job in as_completed(jobs):
            scene = jobs[job]
            previous, _ = saved_rows(root/'train'/scene/'pairs.csv',root,scene,
                                     set(dict(scenes)[scene]))
            try:
                rows = job.result()
            except (OSError, ValueError, KeyError, BadZipFile, requests.RequestException) as exc:
                errors[scene] = str(exc)
                print(f'{scene}: {exc}',flush=True)
                rows = previous
            fresh = rows[completed_counts[scene]:]
            completed_frames += len(fresh)
            source_bytes += sum(int(r['source_compressed_bytes']) for r in fresh)
            output_bytes += sum(int(r['rgb_bytes'])+int(r['depth_bytes']) for r in fresh)
            if len(rows)==expected_scene_frames[scene]:
                count += 1
                print(f'{count}/{EXPECTED_SCENES} scenes, {completed_frames:,}/{EXPECTED_FRAMES:,} pairs, '
                      f'{output_bytes/2**30:.2f} GiB. {scene}',flush=True)
            dump(progress,dict(frames=completed_frames,scenes=count,target=EXPECTED_FRAMES,
                               output_bytes=output_bytes,selected_member_bytes=source_bytes,
                               elapsed_this_run_s=perf_counter()-start,errors=errors))
    rows,count = collect(root,scenes)
    output_bytes = sum(int(r['rgb_bytes'])+int(r['depth_bytes']) for r in rows)
    dump(progress,dict(frames=len(rows),scenes=count,target=EXPECTED_FRAMES,
                       output_bytes=output_bytes,selected_member_bytes=sum(int(r['source_compressed_bytes']) for r in rows),
                       elapsed_this_run_s=perf_counter()-start,errors=errors))
    if len(rows)==EXPECTED_FRAMES and count==EXPECTED_SCENES:
        write_rows(root/'pairs.csv',sorted(rows,key=lambda r:(r['scene'],r['sequence'],r['frame'])))
        dump(root/'complete.json',dict(plan,manifest_sha256=sha(root/'pairs.csv'),output_bytes=output_bytes))
        print(f'Complete: {len(rows):,} pairs. {root / "pairs.csv"}',flush=True)
    elif not args.max_scenes:
        raise RuntimeError(f'Incomplete: {len(rows):,}/{EXPECTED_FRAMES:,} pairs, errors in {len(errors)} scenes')


if __name__ == '__main__':
    main()
