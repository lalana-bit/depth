"""Restore only the selected raw frames using official archives and HTTP Range."""
import io
import json
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data'


def request(url, start=None, end=None):
    headers = {'User-Agent': 'depth-research-subset/1.0'}
    if start is not None:
        headers['Range'] = f'bytes={start}-{end}'
    for attempt in range(4):
        try:
            response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90)
            if start is not None and response.status != 206:
                response.close()
                raise RuntimeError('Server must support HTTP Range; refusing full-archive download')
            return response
        except Exception:
            if attempt == 3:
                raise


def fetch(url, start, size):
    with request(url, start, start+size-1) as response:
        data = response.read()
    if len(data) != size:
        raise IOError('Incomplete HTTP range')
    return data


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with request(url, 0, 0) as r:
            self.size = int(r.headers['Content-Range'].split('/')[-1])

    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.size) + offset
        return self.pos

    def read(self, n=-1):
        n = min(self.size-self.pos, n if n >= 0 else self.size)
        if n <= 0: return b''
        data = fetch(self.url, self.pos, n)
        self.pos += len(data)
        return data


def hypersim(entry):
    scene, camera = entry['scene'], entry['camera']
    base = ROOT/'hypersim'/scene
    targets = [(frame, kind, base/kind/f'{frame}.h5') for frame in entry['frames'] for kind in ['depth', 'hdr']]
    missing = [item for item in targets if not item[2].exists()]
    if not missing:
        print(f'Hypersim {scene}: raw files already present', flush=True)
        return
    url = f'https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip'
    with zipfile.ZipFile(RemoteZip(url)) as archive:
        for frame, kind, target in missing:
            folder, suffix = ('geometry_hdf5', 'depth_meters') if kind == 'depth' else ('final_hdf5', 'color')
            name = f'{scene}/images/scene_{camera}_{folder}/frame.{frame}.{suffix}.hdf5'
            data = archive.read(name)  # zipfile also verifies member CRC.
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            print(f'Downloaded {scene}/{kind}/{frame}', flush=True)


def tar_headers(data, start):
    for i in range(0, len(data)-511, 512):
        block = data[i:i+512]
        if block[257:262] != b'ustar': continue
        try:
            member = tarfile.TarInfo.frombuf(block, 'utf-8', 'strict')
            if member and member.name.startswith('Scene'):
                yield start+i, member
        except (tarfile.HeaderError, UnicodeError): pass


def locate(url, target, size):
    # Official uncompressed VKITTI members are ordered by path.
    low, high = 0, size//512-1
    while low <= high:
        middle = (low+high)//2
        start, found = middle*512, None
        for amount in [256*1024, 1024*1024]:
            found = next(tar_headers(fetch(url, start, min(amount, size-start)), start), None)
            if found: break
        if found is None:
            high = middle-1
            continue
        offset, member = found
        if member.name == target: return offset
        if member.name < target: low = middle+1
        else: high = middle-1
    start = max(0, (low-1)*512)
    for offset, member in tar_headers(fetch(url, start, min(2*1024*1024, size-start)), start):
        if member.name == target: return offset
    raise RuntimeError(f'Archive member not located: {target}')


def vkitti(entry, kind):
    scene, camera, variation = entry['scene'], entry['camera'], entry['variation']
    suffix = 'jpg' if kind == 'rgb' else 'png'
    base = ROOT/'vkitti'/scene/kind
    frames = set(entry['frames'])
    if all((base/f'{frame}.{suffix}').exists() for frame in frames):
        print(f'VKITTI {scene} {kind}: already present', flush=True)
        return
    url = f'https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_{kind}.tar'
    first = min(frames)
    target = f'{scene}/{variation}/frames/{kind}/{camera}/{kind}_{first}.{suffix}'
    cache = ROOT/'meta/sources'/f'{scene}_{kind}_offset.json'
    if cache.exists():
        known = json.loads(cache.read_text(encoding='utf-8'))
        offset = known['offset'] if known['target'] == target else None
    else:
        offset = None
    if offset is None:
        if scene == 'Scene01' and first == '00000':
            offset = 0
        else:
            with request(url,0,0) as r: size=int(r.headers['Content-Range'].split('/')[-1])
            offset = locate(url, target, size)
    # Conservative prefix bound for these selected consecutive frames.
    chunks = max(8, (int(max(frames))-int(first)+1))
    def chunk(i): return fetch(url, offset+i*512*1024, 512*1024)
    with ThreadPoolExecutor(max_workers=4) as pool:
        data = b''.join(pool.map(chunk, range(chunks)))
    extracted = set()
    prefix = f'{scene}/{variation}/frames/{kind}/{camera}/{kind}_'
    with tarfile.open(fileobj=io.BytesIO(data), mode='r|') as archive:
        for member in archive:
            if member.isfile() and member.name.startswith(prefix) and member.name.endswith('.'+suffix):
                frame = member.name[len(prefix):].removesuffix('.'+suffix)
                if frame in frames:
                    base.mkdir(parents=True,exist_ok=True)
                    (base/f'{frame}.{suffix}').write_bytes(archive.extractfile(member).read())
                    extracted.add(frame)
                    if extracted == frames: break
    if extracted != frames:
        raise RuntimeError(f'Incomplete extraction: {scene} {kind}')
    print(f'Downloaded VKITTI {scene} {kind}: {len(extracted)} images', flush=True)


def main():
    plan = json.loads((ROOT/'meta/plan.json').read_text(encoding='utf-8'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = []
        for entry in plan['scenes']:
            if entry['dataset'] == 'hypersim': futures.append(pool.submit(hypersim, entry))
            else: futures.extend(pool.submit(vkitti, entry, kind) for kind in ['rgb','depth'])
        for future in futures: future.result()


if __name__ == '__main__': main()
