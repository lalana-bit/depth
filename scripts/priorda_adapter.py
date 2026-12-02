"""Run official PriorDA ViT-S coarse/fine code on the shared frozen DAV2 prior.

Only the optional compiled KNN backend is replaced by scipy's exact cKDTree.
Official fitting, random perturbation, normalization and fine network are kept.
"""
import runtime
import sys,types
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree


SMALL = runtime.ROOT / 'models/prior_depth_anything_vits.pth'
SMALL_SHA256 = 'b359539a8c02d9426c48f92f4dd472e81c99e1a87c6030b7ec26427a8263da0b'
MONO = runtime.ROOT / 'models/dav2_small.pth'
MONO_SHA256 = '715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378'


def exact_knn(x,y,k,batch_x=None,batch_y=None):
    """torch_cluster.knn-compatible indices; preserve query and source ordering."""
    source=x.detach().cpu().numpy();query=y.detach().cpu().numpy()
    bx=np.zeros(len(source),dtype=int) if batch_x is None else batch_x.detach().cpu().numpy()
    by=np.zeros(len(query),dtype=int) if batch_y is None else batch_y.detach().cpu().numpy()
    neighbors=np.empty((len(query),k),dtype=np.int64)
    for batch in np.unique(by):
        source_index=np.flatnonzero(bx==batch);query_index=np.flatnonzero(by==batch)
        if len(source_index)<k:raise ValueError('Insufficient observations for official KNN')
        _,index=cKDTree(source[source_index]).query(query[query_index],k=k,workers=8)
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
        args=Arguments();args.extra_condition='error';args.frozen_model_size='vits';args.conditioned_model_size='vits'
        self.predictor=CachedPrediction()
        self.completion=DepthCompletion.__new__(DepthCompletion);torch.nn.Module.__init__(self.completion)
        self.completion.args=args;self.completion.K=5;self.completion.device=device
        self.completion.depth_model=self.predictor
        self.cached=CachedCompletion()
        model=build_backbone(depth_size='vits',encoder_cond_dim=3);model.construct_aux_layers()
        checkpoint=torch.load(SMALL,map_location='cpu',weights_only=True)
        state={k.replace('module.',''):v for k,v in checkpoint['model'].items()}
        model.load_state_dict(state,strict=True)
        model.to(device).eval().requires_grad_(False)
        self.pipeline=PriorDepthAnything.__new__(PriorDepthAnything);torch.nn.Module.__init__(self.pipeline)
        self.pipeline.args=args;self.pipeline.device=device;self.pipeline.completion=self.cached
        self.pipeline.model=model;self.pipeline.coarse_only=False
        self.pipeline.eval()

    @torch.no_grad()
    def conditions(self, images, sparse, mask, mono, seed):
        torch.manual_seed(seed)
        self.predictor.prediction = torch.as_tensor(mono[None], device=self.device)
        try:
            result = self.completion(images=images, sparse_depths=sparse, sparse_masks=mask, pattern='shared_cache')
        finally:
            self.predictor.prediction = None
        return result

    def predict(self, images, sparse, mask, conditions):
        return self.predict_batch(images, sparse, mask, conditions)[0, 0]

    def predict_batch(self, images, sparse, mask, conditions):
        self.cached.output = conditions
        try:
            return self.pipeline(images, sparse, mask)
        finally:
            self.cached.output = None


def load_mono(device='cuda:0'):
    sys.path.insert(0, str(runtime.ROOT / 'models/dav2'))
    from depth_anything_v2.dpt import DepthAnythingV2
    mono = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
    mono.load_state_dict(torch.load(MONO, map_location='cpu', weights_only=True))
    return mono.to(device).eval().requires_grad_(False)
