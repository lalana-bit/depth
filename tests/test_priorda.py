import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import runtime
import unittest
import numpy as np
import torch
from scipy.spatial import cKDTree
from priorda_adapter import exact_knn,sdpa_attention


class OfficialCompatibilityTests(unittest.TestCase):
    def test_parallel_knn_keeps_single_thread_tie_order(self):
        source = np.array([(-2, 0), (-1, -1), (-1, 1), (0, -2), (0, 2),
                           (1, -1), (1, 1), (2, 0)], dtype=np.float32)
        queries = np.tile([(0, 0), (0, 1), (1, 0), (-1, 1)], (128, 1)).astype(np.float32)
        _, expected = cKDTree(source).query(queries, k=5, workers=1)
        pairs = exact_knn(torch.from_numpy(source), torch.from_numpy(queries), 5).numpy()
        np.testing.assert_array_equal(pairs[0], np.repeat(np.arange(len(queries)), 5))
        np.testing.assert_array_equal(pairs[1].reshape(-1, 5), expected)

    def test_knn_is_exact_and_respects_batches(self):
        rng=np.random.default_rng(42)
        source=rng.normal(size=(20,2)).astype('float32');query=rng.normal(size=(8,2)).astype('float32')
        bx=np.repeat([0,1],10).astype('float32');by=np.repeat([0,1],4).astype('float32')
        pairs=exact_knn(torch.tensor(source),torch.tensor(query),3,torch.tensor(bx),torch.tensor(by)).numpy()
        indices=pairs[1].reshape(8,3)
        for i in range(8):
            allowed=np.flatnonzero(bx==by[i]);expected=allowed[np.argsort(np.sum((source[allowed]-query[i])**2,axis=1))[:3]]
            np.testing.assert_array_equal(indices[i],expected)

    def test_attention_kernel_matches_official_formula(self):
        import types
        if 'torch_cluster' not in sys.modules:
            module=types.ModuleType('torch_cluster');module.knn=exact_knn;sys.modules['torch_cluster']=module
        sys.path.insert(0,str(runtime.ROOT/'models/priorda'))
        from prior_depth_anything.depth_anything_v2.dinov2_layers.attention import Attention
        torch.manual_seed(42)
        module=Attention(dim=96,num_heads=4,qkv_bias=True).eval()
        x=torch.randn(2,37,96)
        with torch.no_grad():
            b,n,c=x.shape
            qkv=module.qkv(x).reshape(b,n,3,module.num_heads,c//module.num_heads).permute(2,0,3,1,4)
            q,k,v=qkv[0]*module.scale,qkv[1],qkv[2]
            attention=(q@k.transpose(-2,-1)).softmax(dim=-1)
            expected=module.proj((attention@v).transpose(1,2).reshape(b,n,c))
            actual=sdpa_attention(module,x)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)


if __name__=='__main__':unittest.main()
