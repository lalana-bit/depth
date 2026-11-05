"""Run official frozen DAV2 Small on each RGB, caching native-size relative predictions."""
import runtime
import csv,json,time,sys
from pathlib import Path
import numpy as np
import torch
import cv2

ROOT=runtime.ROOT


def main():
    torch.set_num_threads(4)
    sys.path.insert(0,str(ROOT/'models/dav2'))
    from depth_anything_v2.dpt import DepthAnythingV2
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384])
    model.load_state_dict(torch.load(ROOT/'models/dav2_small.pth',map_location='cpu',weights_only=True))
    model.to(device).eval()
    with (ROOT/'data/pairs.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    records=[]
    for r in rows:
        target=ROOT/'models/mono'/r['dataset']/r['scene']/f'{r["frame"]}.npz'
        if target.exists():continue
        image=cv2.imread(str(ROOT/'data'/r['rgb']))
        if device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        prediction=model.infer_image(image,input_size=518)
        if device=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,prediction=prediction.astype(np.float32),seconds=np.array(seconds))
        records.append(dict(dataset=r['dataset'],scene=r['scene'],frame=r['frame'],seconds=seconds))
        print(f'Mono {r["scene"]}/{r["frame"]}: {seconds:.2f}s',flush=True)
    (ROOT/'models/mono_run.json').write_text(json.dumps(dict(device=device,model='DAV2 Small',input_size=518,records=records),indent=2),encoding='utf-8')


if __name__=='__main__':main()
