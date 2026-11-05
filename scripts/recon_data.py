"""Fixed scene split and the already-generated, shared random observations."""
import runtime
import csv,json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image

ROOT=runtime.ROOT
SPLIT={'ai_001_001':'train','ai_001_002':'train','ai_001_004':'train','Scene01':'train',
       'ai_002_001':'dev','Scene02':'dev','ai_003_001':'test','Scene20':'test'}


def rows():
    with (ROOT/'data/pairs.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load(row):
    path=ROOT/'data'/row['depth']
    if path.suffix=='.h5':
        with h5py.File(path) as f:depth=f['dataset'][:].astype(np.float32)
        valid=np.isfinite(depth)&(depth>0)
    else:
        raw=np.asarray(Image.open(path));depth=raw.astype(np.float32)*np.float32(.01)
        valid=(raw>0)&(raw<65535)
    rgb=np.asarray(Image.open(ROOT/'data'/row['rgb']).convert('RGB'))
    return depth,valid,rgb


def observation(row,count):
    path=ROOT/'results/samples'/row['dataset']/row['scene']/f'{row["frame"]}_random_{count}.npz'
    with np.load(path) as z:
        return z['x'].copy(),z['y'].copy(),z['depth_m'].copy(),z['mask'].copy()


def write_protocol(output):
    output.mkdir(parents=True,exist_ok=True)
    data=dict(seed=42,sampling='existing random masks, unchanged',counts=[100,500,2000],
        split_by_scene=SPLIT,train_frames=50,dev_frames=10,test_frames=10,
        evaluation='all valid unobserved pixels at original resolution',
        consistency='all outputs projected onto the exact observed metric depth values',
        split_note='Exploratory split fixed before reconstruction scores; pretraining data of DAV2 overlaps dataset families, so monocular results are not a clean unseen-dataset benchmark.')
    (output/'protocol.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
