"""DCT sparse recovery using the existing PyLops FISTA solver (no training).

The same operator solves direct depth recovery and corrections to a frozen
PriorDA prediction. No RGB, dense GT, or validity mask is an optimizer input.
"""
import runtime
import time,os
from pathlib import Path
# Keep optional CUDA compiler headers and cache inside this workspace.
if (runtime.ROOT/'.deps/nvidia/cuda_runtime').exists():
    os.environ.setdefault('CUDA_PATH',str(runtime.ROOT/'.deps/nvidia/cuda_runtime'))
os.environ.setdefault('CUPY_CACHE_DIR',str(runtime.ROOT/'.deps/cupy_cache'))
_DLL_HANDLES=[]
if os.name=='nt':
    # PyLops discovers optional CuPy during import even for CPU solving.
    # Reuse the already configured CUDA environment's DLLs read-only.
    for directory in [runtime.ROOT/'.deps/nvidia/cuda_runtime/bin',
                      Path('E:/pytorch_CUDA/Lib/site-packages/torch/lib')]:
        if directory.exists():_DLL_HANDLES.append(os.add_dll_directory(str(directory)))
import numpy as np
from scipy.fft import dctn, idctn
from pylops import LinearOperator
from pylops.optimization.sparsity import fista


def backend_tools(backend):
    if backend=='cpu':return np,dctn,idctn,lambda a:np.asarray(a)
    if backend!='cuda':raise ValueError(backend)
    import torch
    if os.name=='nt' and not _DLL_HANDLES:
        _DLL_HANDLES.append(os.add_dll_directory(str(Path(torch.__file__).parent/'lib')))
    import cupy as cp
    from cupyx.scipy.fft import dctn as cdctn,idctn as cidctn
    return cp,cdctn,cidctn,cp.asnumpy


def sensing_operator(shape, x, y, backend='cpu'):
    """B = pixel_selection @ inverse_orthonormal_2D_DCT, matrix-free."""
    size=int(np.prod(shape));indices=np.ravel_multi_index((y,x),shape)
    if len(np.unique(indices))!=len(indices):raise ValueError('Repeated measurement coordinates')
    xp,forward,inverse,_=backend_tools(backend);ii=xp.asarray(indices)
    class PixelDCT(LinearOperator):
        def __init__(self):super().__init__(dtype=np.float32,shape=(len(x),size))
        def _matvec(self,coefficients):
            return inverse(coefficients.reshape(shape),norm='ortho').ravel()[ii]
        def _rmatvec(self,measurements):
            image=xp.zeros(size,dtype=xp.float32);image[ii]=measurements.ravel()
            return forward(image.reshape(shape),norm='ortho').ravel()
    return PixelDCT()


def recover(shape,x,y,values,prior=None,lambda_ratio=.01,iterations=200,backend='cpu'):
    """min 0.5||B alpha-b||_2^2 + lambda||alpha||_1, alpha0=0.

    prior=None: direct CS; otherwise recover a DCT-sparse correction to the
    RAW (unprojected) network depth. Using a projected network output would
    make b identically zero and would not test residual reconstruction.
    """
    start=time.perf_counter()
    xp,forward,inverse,to_numpy=backend_tools(backend)
    ix=xp.asarray(x);iy=xp.asarray(y)
    scale=max(float(np.median(values)),1e-6)
    origin=xp.zeros(shape,xp.float32) if prior is None else xp.asarray(prior,dtype=xp.float32)/scale
    measurements=xp.asarray(values,dtype=xp.float32)/scale
    residual=measurements-origin[iy,ix]
    op=sensing_operator(shape,x,y,backend)
    gradient0=op.H@residual
    lambda_max=float(xp.max(xp.abs(gradient0)))
    regularization=lambda_ratio*lambda_max
    # PyLops 2.6.0 uses threshold=eps*alpha/2. Passing 2*lambda
    # implements the objective above; its returned cost uses another eps
    # convention, so compute/report our objective independently.
    if lambda_max==0:
        coefficients=xp.zeros(int(np.prod(shape)),xp.float32);used=0
    else:
        coefficients,used,_=fista(op,residual,x0=xp.zeros(int(np.prod(shape)),xp.float32),
            niter=iterations,eps=2*regularization,alpha=1.,tol=0.,show=False)
    correction=inverse(coefficients.reshape(shape),norm='ortho')
    raw=(origin+correction)*scale
    before_projection=xp.abs(raw[iy,ix]-xp.asarray(values))
    result=np.maximum(to_numpy(raw),0).astype(np.float32)
    result[y,x]=values
    fit=op@coefficients-residual
    smooth_gradient=op.H@fit
    prox=xp.sign(coefficients-smooth_gradient)*xp.maximum(xp.abs(coefficients-smooth_gradient)-regularization,0)
    objective=.5*float(xp.dot(fit,fit))+regularization*float(xp.abs(coefficients).sum())
    diagnostics=dict(iterations=int(used),lambda_ratio=lambda_ratio,lambda_max=lambda_max,
        regularization=regularization,scale_m=scale,
        backend=backend,input_measurement_residual_mae_m=float(xp.abs(residual).mean()*scale),
        raw_observed_mae_m=float(before_projection.mean()),raw_observed_max_error_m=float(before_projection.max()),
        negative_fraction_before_projection=float((raw<0).mean()),
        coefficient_nonzero_fraction=float((coefficients!=0).mean()),
        objective_initial=.5*float(xp.dot(residual,residual)),objective_final=objective,
        prox_gradient_relative_norm=float(xp.linalg.norm(coefficients-prox)/max(float(xp.linalg.norm(gradient0)),1e-12)),
        correction_rms_m=float(xp.sqrt(xp.mean((correction*scale)**2))),
        seconds=time.perf_counter()-start)
    return result,diagnostics
