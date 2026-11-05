"""Keep a small, traceable set of primary CS/depth references in the workspace."""
from pathlib import Path
import json,hashlib
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT=Path(__file__).resolve().parents[1]
PAPERS=[
    ('bora2017_csgm.pdf','Compressed Sensing using Generative Models','ICML 2017',
     'https://proceedings.mlr.press/v70/bora17a/bora17a.pdf'),
    ('dhar2018_sparsegen.pdf','Modeling Sparse Deviations for Compressed Sensing using Generative Models','ICML 2018',
     'https://proceedings.mlr.press/v80/dhar18a/dhar18a.pdf'),
    ('ma_sparse_depth.pdf','Sparse Depth Sensing for Resource-Constrained Robots','arXiv 1703.01398; journal version IJRR 2019',
     'https://arxiv.org/pdf/1703.01398'),
    ('viola2025_marigold_dc.pdf','Marigold-DC: Zero-Shot Monocular Depth Completion with Guided Diffusion','ICCV 2025',
     'https://openaccess.thecvf.com/content/ICCV2025/papers/Viola_Marigold-DC_Zero-Shot_Monocular_Depth_Completion_with_Guided_Diffusion_ICCV_2025_paper.pdf')]


def main():
    folder=ROOT/'references/cs';folder.mkdir(parents=True,exist_ok=True)
    def fetch(item):
        name,title,venue,url=item;path=folder/name
        if not path.exists():
            r=requests.get(url,timeout=120);r.raise_for_status()
            if not r.content.startswith(b'%PDF'):raise ValueError(f'Not a PDF: {name}')
            path.write_bytes(r.content)
        data=path.read_bytes()
        return dict(file=name,title=title,venue=venue,url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(fetch,PAPERS))
    (folder/'sources.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps([dict(file=r['file'],bytes=r['bytes']) for r in records],indent=2))


if __name__=='__main__':main()
