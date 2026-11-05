import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import runtime
import unittest
import numpy as np
from prior_core import calibrate,linear_depth


class PriorTests(unittest.TestCase):
    def test_global_and_local_fit_exact_inverse_relation(self):
        yy,xx=np.indices((24,32));p=(xx+yy*.1).astype(np.float32)
        truth=(1/(.03*p+.5)).astype(np.float32)
        x=np.array([1,29,2,28,16,8]);y=np.array([1,2,21,20,12,8]);values=truth[y,x]
        for mode in ['global','local','weighted']:
            out,_=calibrate(p,x,y,values,truth,mode)
            np.testing.assert_allclose(out,truth,atol=2e-5)
            self.assertTrue(np.array_equal(out[y,x],values))

    def test_degenerate_prior_is_finite_and_preserves_observations(self):
        p=np.ones((24,32),dtype=np.float32)
        x=np.array([1,29,2,28,16,8]);y=np.array([1,2,21,20,12,8]);v=np.array([1,2,3,4,5,6],dtype=np.float32)
        initial=linear_depth(p.shape,x,y,v)
        for mode in ['global','local','weighted']:
            out,info=calibrate(p,x,y,v,initial,mode)
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(np.array_equal(out[y,x],v))
            if mode!='global':self.assertEqual(info['local_fallback_fraction'],1.)

    def test_weighted_equivalent_to_official_weighted_least_squares(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=5);y=rng.normal(size=5);d=np.array([1,2,3,5,9.])
        w=1/d;w/=w.sum();matrix=np.column_stack([x,np.ones(5)])
        expected=np.linalg.lstsq(matrix*w[:,None],y*w,rcond=None)[0]
        objective_weight=w*w;objective_weight/=objective_weight.sum()
        mx=np.sum(objective_weight*x);my=np.sum(objective_weight*y)
        slope=np.sum(objective_weight*(x-mx)*(y-my))/np.sum(objective_weight*(x-mx)**2)
        np.testing.assert_allclose([slope,my-slope*mx],expected,atol=1e-12)


if __name__=='__main__':unittest.main()
