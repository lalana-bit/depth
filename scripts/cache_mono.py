"""Fresh RGB-only DA V2 Small cache for the current Z experiment."""
import runtime
import gc, sys, time
import numpy as np
import torch
import cv2
from experiment import ROOT, STORE, relative, sha


def prepare(rows):
    sys.path.insert(0,str(ROOT/'models/dav2'))
    from depth_anything_v2.dpt import DepthAnythingV2
    model=None
    checkpoint_hash=sha(ROOT/'models/dav2_small.pth')
    for i,row in enumerate(rows):
        target=STORE/'mono'/relative(row)
        rgb_hash=sha(row['rgb'])
        if target.exists():
            with np.load(target,allow_pickle=False) as a:
                if str(a['rgb_sha256'])!=rgb_hash or str(a['checkpoint_sha256'])!=checkpoint_hash:
                    raise ValueError('Monocular cache source changed')
            continue
        if model is None:
            model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384])
            model.load_state_dict(torch.load(ROOT/'models/dav2_small.pth',map_location='cpu',weights_only=True))
            model.cuda().eval().requires_grad_(False)
        rgb=cv2.imread(str(row['rgb']))
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.inference_mode():p=model.infer_image(rgb,input_size=518)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        if not np.isfinite(p).all():raise ValueError('Nonfinite DA prior')
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.savez_compressed(f,prediction=p.astype(np.float32),seconds=seconds,
                rgb_sha256=rgb_hash,checkpoint_sha256=checkpoint_hash,origin='fresh_forward_z_protocol_v1')
        temp.replace(target)
        if (i+1)%20==0:print('Fresh DA prior',i+1,'/',len(rows),flush=True)
    del model;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    import z_data
    torch.set_num_threads(4)
    prepare(z_data.pairs())
