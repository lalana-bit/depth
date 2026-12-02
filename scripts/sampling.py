"""Four fixed samplers: global/stratified random and alpha0/alpha1 clustering."""
import runtime
import numpy as np
import warnings
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2

COUNTS=[20,50,100]
METHODS=['random','stratified','spatial_cluster','depth_cluster']


def partition_cells(height, width, count):
    """Exactly count rectangular cells, with roughly square cell shapes."""
    bands = max(1, min(height, int(round(np.sqrt(count * height / width)))))
    bands = max(bands, int(np.ceil(count / width)))
    edges = np.linspace(0, height, bands + 1, dtype=int)
    for band in range(bands):
        columns = count // bands + (band < count % bands)
        xs = np.linspace(0, width, columns + 1, dtype=int)
        for col in range(columns):
            yield edges[band], edges[band + 1], xs[col], xs[col + 1]


def select_points(valid, count, strategy, rng, edges=None):
    h, w = valid.shape
    available = np.flatnonzero(valid)
    if len(available) < count:
        raise ValueError(f'Need {count} valid pixels; only {len(available)} available')
    if strategy=='random':
        return rng.choice(available,count,replace=False),0
    if strategy not in ('grid','stratified'):
        raise ValueError('Unknown strategy: '+strategy)
    selected = []
    empty = 0
    for y0, y1, x0, x1 in partition_cells(h, w, count):
        ys, xs = np.nonzero(valid[y0:y1, x0:x1])
        if not len(ys):
            empty += 1
            continue
        if strategy == 'grid':
            index = np.argmin((ys - (y1 - y0 - 1) / 2) ** 2 + (xs - (x1 - x0 - 1) / 2) ** 2)
        else:
            index = rng.integers(len(ys))
        selected.append((ys[index] + y0) * w + xs[index] + x0)
    if empty:
        remaining = np.setdiff1d(available, np.asarray(selected, dtype=np.int64), assume_unique=False)
        if strategy == 'grid':
            indices = np.linspace(0, len(remaining) - 1, empty, dtype=int)
            selected.extend(remaining[indices])
        else:
            selected.extend(rng.choice(remaining, empty, replace=False))
    return (np.asarray(selected, dtype=np.int64), empty)


def normalize(prior,eligible):
    lo,hi=np.percentile(prior[eligible],[1,99])
    return np.clip((prior.astype(np.float64)-lo)/max(float(hi-lo),1e-8),0,1)


def clustered(prior,eligible,count,seed=42,depth_weight=1.,pool_size=20000):
    """Existing K-means++, then select a real member closest to each centroid.

    The same function with depth_weight=0 is the spatial-only ablation.
    No metric depth values, model errors or RGB textures are inputs.
    """
    if prior.shape!=eligible.shape or eligible.sum()<count or not 1<=count<=pool_size:
        raise ValueError('Need a matching prior and enough eligible pixels')
    if not np.isfinite(prior[eligible]).all():raise ValueError('Nonfinite relative prior')
    rng=np.random.default_rng(seed);h,w=eligible.shape
    available=np.flatnonzero(eligible)
    pool=np.sort(rng.choice(available,min(pool_size,len(available)),replace=False))
    yy,xx=np.divmod(pool,w);p=normalize(prior,eligible)
    feature=np.column_stack([xx/max(w-1,1),yy/max(h-1,1),depth_weight*p.flat[pool]])
    best=None
    for _ in range(3):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            centres,labels=kmeans2(feature,count,iter=30,minit='++',rng=rng)
        residual=np.sum((feature-centres[labels])**2,axis=1)
        loss=float(residual.mean())
        if best is None or loss<best[0]:best=(loss,centres,labels,residual)
    loss,centres,labels,residual=best;chosen=[];empty=0
    for group in range(count):
        members=np.flatnonzero(labels==group)
        if len(members):chosen.append(int(pool[members[np.argmin(residual[members])]]))
        else:empty+=1
    # Rare empty clusters: preserve the exact budget using unused pool members.
    unused=~np.isin(pool,chosen)
    distance=cKDTree(feature[np.isin(pool,chosen)]).query(feature)[0]**2
    while len(chosen)<count:
        index=int(np.argmax(np.where(unused,distance,-1)))
        chosen.append(int(pool[index]));unused[index]=False
        distance=np.minimum(distance,np.sum((feature-feature[index])**2,axis=1))
    selected=np.asarray(chosen,dtype=np.int64)
    assert len(np.unique(selected))==count and eligible.flat[selected].all()
    return selected,dict(pool_pixels=len(pool),feature_mse=loss,empty_clusters=empty)
