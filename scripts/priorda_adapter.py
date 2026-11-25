"""Run official PriorDA v1.1 coarse/fine code on the shared frozen DAV2 cache.

Only the optional compiled KNN backend is replaced by scipy's exact cKDTree.
Official fitting, random perturbation, normalization and fine network are kept.
"""
import runtime
import sys,types,time
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree


def exact_knn(x,y,k,batch_x=None,batch_y=None):
    """torch_cluster.knn-compatible indices; preserve query and source ordering."""
    source=x.detach().cpu().numpy();query=y.detach().cpu().numpy()
    bx=np.zeros(len(source),dtype=int) if batch_x is None else batch_x.detach().cpu().numpy()
    by=np.zeros(len(query),dtype=int) if batch_y is None else batch_y.detach().cpu().numpy()
    neighbors=np.empty((len(query),k),dtype=np.int64)
    for batch in np.unique(by):
        source_index=np.flatnonzero(bx==batch);query_index=np.flatnonzero(by==batch)
        if len(source_index)<k:raise ValueError('Insufficient observations for official KNN')
        _,index=cKDTree(source[source_index]).query(query[query_index],k=k)
        neighbors[query_index]=source_index[np.asarray(index).reshape(len(query_index),k)]
    pairs=np.stack([np.repeat(np.arange(len(query)),k),neighbors.ravel()])
    return torch.as_tensor(pairs,dtype=torch.long,device=x.device)


class CachedPrediction(torch.nn.Module):
    def __init__(self):super().__init__();self.prediction=None
    def forward(self,*args,**kwargs):return self.prediction[:,None]


class CachedCompletion(torch.nn.Module):
    def __init__(self):super().__init__();self.output=None
    def forward(self,*args,**kwargs):return self.output


def sdpa_attention(self,x):
    """Same scaled dot-product attention, using PyTorch's memory-efficient kernel."""
    batch,tokens,channels=x.shape
    qkv=self.qkv(x).reshape(batch,tokens,3,self.num_heads,channels//self.num_heads).permute(2,0,3,1,4)
    q,k,v=qkv.unbind(0)
    result=F.scaled_dot_product_attention(q,k,v,dropout_p=self.attn_drop.p if self.training else 0.)
    result=result.transpose(1,2).reshape(batch,tokens,channels)
    return self.proj_drop(self.proj(result))


class OfficialPriorDA:
    def __init__(self,device='cuda:0'):
        sys.path.insert(0,str(runtime.ROOT/'models/priorda'))
        # No package installation or changes to the user's CUDA environment.
        if 'torch_cluster' not in sys.modules:
            module=types.ModuleType('torch_cluster');module.knn=exact_knn
            sys.modules['torch_cluster']=module
        from prior_depth_anything import PriorDepthAnything
        from prior_depth_anything.depth_completion import DepthCompletion
        from prior_depth_anything.depth_anything_v2 import build_backbone
        from prior_depth_anything.utils import Arguments
        from prior_depth_anything.depth_anything_v2.dinov2_layers.attention import Attention
        # Official source prefers xFormers; use the equivalent built-in PyTorch kernel.
        Attention.forward=sdpa_attention
        self.device=device
        args=Arguments();args.extra_condition='spmask';args.frozen_model_size='vits';args.conditioned_model_size='vitb'
        self.predictor=CachedPrediction()
        self.completion=DepthCompletion.__new__(DepthCompletion);torch.nn.Module.__init__(self.completion)
        self.completion.args=args;self.completion.K=5;self.completion.device=device
        self.completion.depth_model=self.predictor
        self.cached=CachedCompletion()
        model=build_backbone(depth_size='vitb',encoder_cond_dim=3);model.construct_aux_layers()
        checkpoint=torch.load(runtime.ROOT/'models/prior_depth_anything_vitb_1_1.pth',map_location='cpu',weights_only=True)
        state={k.replace('module.',''):v for k,v in checkpoint['model'].items()}
        model.load_state_dict(state,strict=True)
        model.to(device).eval().requires_grad_(False)
        self.pipeline=PriorDepthAnything.__new__(PriorDepthAnything);torch.nn.Module.__init__(self.pipeline)
        self.pipeline.args=args;self.pipeline.device=device;self.pipeline.completion=self.cached
        self.pipeline.model=model;self.pipeline.coarse_only=False
        self.pipeline.eval()

    @torch.inference_mode()
    def infer(self,rgb,x,y,values,mono,seed=42,capture_conditions=False):
        torch.manual_seed(seed)
        images=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))[None]).to(self.device)
        sparse=torch.zeros((1,1,*mono.shape),dtype=torch.float32,device=self.device)
        mask=torch.zeros_like(sparse,dtype=torch.bool)
        ix=torch.as_tensor(x,device=self.device);iy=torch.as_tensor(y,device=self.device)
        sparse[0,0,iy,ix]=torch.as_tensor(values,device=self.device);mask[0,0,iy,ix]=True
        self.predictor.prediction=torch.as_tensor(mono[None],device=self.device)
        torch.cuda.synchronize();start=time.perf_counter()
        self.cached.output=self.completion(images=images,sparse_depths=sparse,sparse_masks=mask,pattern='shared_cache')
        self.pipeline.coarse_only=True
        coarse=self.pipeline(images=images,sparse_depths=sparse,sparse_masks=mask)
        torch.cuda.synchronize();coarse_seconds=time.perf_counter()-start
        start=time.perf_counter();self.pipeline.coarse_only=False
        fine=self.pipeline(images=images,sparse_depths=sparse,sparse_masks=mask)
        torch.cuda.synchronize();fine_seconds=time.perf_counter()-start
        result=dict(priorda_coarse=coarse[0,0].cpu().numpy(),priorda_full=fine[0,0].cpu().numpy())
        if capture_conditions:
            result['_coarse_inverse']=self.cached.output['scaled_preds'][0].cpu().numpy()
        for name,array in result.items():
            if not np.isfinite(array).all():raise RuntimeError(f'{name}: nonfinite official prediction')
        self.cached.output=None;self.predictor.prediction=None
        return result,dict(coarse_seconds=coarse_seconds,fine_seconds=fine_seconds)


if __name__=='__main__':
    import z_data
    from experiment import STORE,relative
    from sampling import clustered
    row=z_data.pairs()[0];depth,valid,rgb=z_data.load(row)
    with np.load(STORE/'mono'/relative(row)) as z:mono=z['prediction']
    flat=clustered(mono,valid,20)[0];y,x=np.divmod(flat,depth.shape[1]);v=depth[y,x]
    engine=OfficialPriorDA();predictions,timing=engine.infer(rgb,x,y,v,mono)
    for name,array in predictions.items():print(name,array.shape,float(array.min()),float(array.max()),'sample MAE',float(np.abs(array[y,x]-v).mean()))
    print(timing)
