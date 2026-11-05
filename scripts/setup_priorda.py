"""Download the official pretrained PriorDA v1.1 implementation and checkpoint."""
import runtime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,json,hashlib,os

ROOT=runtime.ROOT


def get(url,stream=False):
    for attempt in range(4):
        try:
            response=requests.get(url,headers={'User-Agent':'depth-prior-study'},timeout=90,stream=stream)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt==3:raise


def main():
    repository='SpatialVision/Prior-Depth-Anything'
    target=ROOT/'models/priorda'
    if (target/'prior_depth_anything/__init__.py').exists():
        tree=dict(sha='main',tree=[dict(path=p.relative_to(target).as_posix()) for p in target.rglob('*') if p.is_file() and p.suffix=='.py'])
    else:
        tree=get(f'https://api.github.com/repos/{repository}/git/trees/main?recursive=1').json()
    paths=[p['path'] for p in tree['tree'] if (p['path'].startswith('prior_depth_anything/') and p['path'].endswith('.py')) or p['path'] in ('LICENSE','README.md')]
    def download(name):
        path=target/name
        if not path.exists():
            data=get(f'https://raw.githubusercontent.com/{repository}/{tree["sha"]}/{name}').content
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        return name
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(download,paths))
    weights=ROOT/'models/prior_depth_anything_vitb_1_1.pth'
    if not weights.exists():
        url='https://huggingface.co/Rain729/Prior-Depth-Anything/resolve/main/'+weights.name+'?download=true'
        response=get(url,True);temp=weights.with_suffix('.part')
        with temp.open('wb') as f:
            for chunk in response.iter_content(1024*1024):
                if chunk:f.write(chunk)
        expected=response.headers.get('Content-Length')
        if expected and temp.stat().st_size!=int(expected):raise IOError('Incomplete model download')
        temp.replace(weights)
    link=ROOT/'models/depth_anything_v2_vits.pth'
    if not link.exists():os.link(ROOT/'models/dav2_small.pth',link)
    actual_hash=hashlib.sha256(weights.read_bytes()).hexdigest()
    expected_hash='bf827963b9e39c1bd3f89d8d93a88979e25483c52c19f33ad13d3ec834a47c42'
    if actual_hash!=expected_hash:raise IOError('Checkpoint differs from the verified official LFS object')
    info=dict(repository=f'https://github.com/{repository}',revision=tree['sha'],version='1.1',
        frozen_model='DAV2 Small (vits), same cached predictor in all prior methods',
        refinement_model='official pretrained vitb v1.1',checkpoint_sha256=actual_hash,official_lfs_hash_verified=True,
        source_sha256={p.relative_to(target).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in target.rglob('*.py')},
        compatibility='Exact cKDTree KNN replaces torch_cluster; numerically equivalent PyTorch SDPA replaces explicit attention when xFormers is absent. Official fitting, normalization and pretrained weights are retained; no training.')
    (ROOT/'models/priorda_source.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(f'PriorDA v1.1 ready: {weights.stat().st_size/1024**2:.1f} MiB',flush=True)


if __name__=='__main__':main()
