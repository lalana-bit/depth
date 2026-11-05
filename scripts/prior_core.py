"""Frozen-model depth calibration, with controlled global/local/weighting ablations."""
import runtime
import numpy as np
from scipy.spatial import cKDTree,Delaunay
from scipy.interpolate import LinearNDInterpolator


def linear_depth(shape,x,y,values):
    yy,xx=np.indices(shape)
    query=np.column_stack([yy.ravel(),xx.ravel()])
    points=np.column_stack([y,x])
    result=LinearNDInterpolator(Delaunay(points),values)(query).astype(np.float32)
    missing=~np.isfinite(result)
    if missing.any():
        _,index=cKDTree(points).query(query[missing])
        result[missing]=values[index]
    result=result.reshape(shape)
    result[y,x]=values
    return result


def calibrate(prediction,x,y,values,initial,mode='global',k=5):
    """Fit inverse measured depth from a fixed monocular inverse-depth prediction.

    The weighted objective uses normalized 1/distance**2 weights: equivalent
    to multiplying both X and y by normalized inverse-distance weights in
    the official PriorDA implementation. Numerical guards apply to all modes.
    """
    assert mode in ['global','local','weighted']
    p=prediction.astype(np.float64)
    p=(p-p.mean())/max(float(p.std()),1e-6)
    measured=p[y,x];target=1/np.maximum(values,1e-6)
    a,b=np.linalg.lstsq(np.column_stack([measured,np.ones(len(values))]),target,rcond=None)[0]
    yy,xx=np.indices(p.shape);query=np.column_stack([yy.ravel(),xx.ravel()])
    tree=cKDTree(np.column_stack([y,x]))
    result=np.empty(p.size,dtype=np.float32)
    local_rejected=0;invalid_global=0;clipped=0
    lo,hi=float(values.min())/4,float(values.max())*4
    for start in range(0,p.size,32768):
        end=min(p.size,start+32768);q=p.ravel()[start:end]
        inverse=a*q+b
        if mode!='global':
            distance,index=tree.query(query[start:end],k=min(k,len(values)))
            weights=np.ones_like(distance) if mode=='local' else 1/np.maximum(distance,1.)**2
            weights/=weights.sum(axis=1,keepdims=True)
            local_p=measured[index];local_y=target[index]
            mp=(weights*local_p).sum(axis=1);my=(weights*local_y).sum(axis=1)
            variance=(weights*(local_p-mp[:,None])**2).sum(axis=1)
            slope=(weights*(local_p-mp[:,None])*(local_y-my[:,None])).sum(axis=1)/(variance+1e-6)
            local_inverse=slope*(q-mp)+my
            good=(variance>1e-6)&(slope>0)&(local_inverse>1e-6)
            inverse=np.where(good,local_inverse,inverse)
            local_rejected+=int((~good).sum())
        valid=np.isfinite(inverse)&(inverse>1e-6)
        depth=np.empty_like(inverse)
        depth[valid]=1/inverse[valid]
        depth[~valid]=initial.ravel()[start:end][~valid]
        invalid_global+=int((~valid).sum())
        clipped+=int(((depth<lo)|(depth>hi)).sum())
        result[start:end]=np.clip(depth,lo,hi)
    result=result.reshape(p.shape);result[y,x]=values
    return result,dict(local_fallback_fraction=local_rejected/p.size,linear_fallback_fraction=invalid_global/p.size,
                       clipped_fraction=clipped/p.size,global_scale=float(a),global_shift=float(b))
