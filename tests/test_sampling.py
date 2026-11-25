import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import runtime
import numpy as np
from sampling import clustered,select_points
from experiment import scores,depth_edges,paired_interval


class CurrentProtocolTests(unittest.TestCase):
    def test_sparse_budget_with_invalid_regions(self):
        valid=np.zeros((35,61),bool);valid[16:]=True;valid[20:27,10:23]=False
        prior=np.ones(valid.shape)
        for n in [20,50,100]:
            choices=[select_points(valid,n,m,np.random.default_rng(42))[0] for m in ['random','stratified']]
            choices += [clustered(prior,valid,n,42,a)[0] for a in [0.,1.]]
            for flat in choices:
                self.assertEqual(len(np.unique(flat)),n)
                self.assertTrue(valid.flat[flat].all())

    def test_relative_affine_invariance_and_spatial_control(self):
        y,x=np.indices((40,60));p=(x+4*y).astype(float);valid=np.ones(p.shape,bool)
        np.testing.assert_array_equal(clustered(p,valid,20)[0],clustered(3*p+9,valid,20)[0])
        np.testing.assert_array_equal(clustered(p,valid,20,depth_weight=0.)[0],clustered(np.cos(p),valid,20,depth_weight=0.)[0])

    def test_held_out_mask_excludes_union_and_keeps_large_errors(self):
        gt=np.ones((5,6),np.float32);valid=np.ones(gt.shape,bool);excluded=np.zeros_like(valid)
        excluded[0,0]=True;pred=gt.copy();pred[0,0]=9999;pred[1,1]=101
        r=scores(pred,gt,valid,excluded,depth_edges(gt,valid))
        self.assertEqual(r['eval_pixels'],29)
        self.assertAlmostEqual(r['mae_m'],100/29)
        self.assertTrue(np.isnan(r['edge_mae_m']))

    def test_paired_bootstrap_does_not_claim_change_for_identical_outputs(self):
        x=np.array([1.,5.,9.,100.]);r=paired_interval(x,x,repeats=1000)
        self.assertEqual(r['ci_low'],0.)
        self.assertEqual(r['ci_high'],0.)

if __name__=='__main__':unittest.main()
