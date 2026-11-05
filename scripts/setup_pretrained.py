"""Fetch official Depth Anything V2 Small sources/weights into this workspace."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import urllib.request
import requests

ROOT=Path(__file__).resolve().parents[1]


def get(url):
    r=requests.get(url,headers={'User-Agent':'depth-reconstruction-study'},timeout=90,stream=True)
    r.raise_for_status()
    r.raw.decode_content=True
    return r


def main():
    source=ROOT/'models/dav2'
    source.mkdir(parents=True,exist_ok=True)
    with get('https://api.github.com/repos/DepthAnything/Depth-Anything-V2/git/trees/main?recursive=1') as r:
        tree=r.json()
    files=[x['path'] for x in tree['tree'] if (x['path'].startswith('depth_anything_v2/') and x['path'].endswith('.py')) or x['path']=='LICENSE']
    def download(name):
        target=source/name
        if not target.exists():
            with get('https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/main/'+name) as r:data=r.content
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        return name
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(download,files))
    target=ROOT/'models/dav2_small.pth'
    if not target.exists():
        url='https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth'
        temp=target.with_suffix('.part')
        with get(url) as r,temp.open('wb') as f:
            while True:
                block=r.raw.read(1024*1024)
                if not block:break
                f.write(block)
            expected=r.headers.get('Content-Length')
        if expected is not None and temp.stat().st_size!=int(expected):raise IOError('Incomplete checkpoint')
        temp.replace(target)
    (source.parent/'dav2_source.json').write_text(json.dumps(dict(repository='https://github.com/DepthAnything/Depth-Anything-V2',
        revision=tree['sha'],model='depth-anything/Depth-Anything-V2-Small',license='Apache-2.0'),indent=2),encoding='utf-8')
    print(f'Official model ready: {target.stat().st_size/1024**2:.1f} MiB',flush=True)


if __name__=='__main__':main()
