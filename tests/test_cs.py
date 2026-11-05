import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import runtime
import numpy as np
from scipy.fft import dctn
from cs_core import sensing_operator,recover


class CompressedSensingTests(unittest.TestCase):
    def test_sampling_operator_adjoint_on_odd_and_even_shapes(self):
        rng=np.random.default_rng(42)
        for shape in [(7,10),(8,12)]:
            coords=rng.choice(np.prod(shape),12,replace=False);y,x=np.unravel_index(coords,shape)
            op=sensing_operator(shape,x,y)
            a=rng.normal(size=np.prod(shape)).astype(np.float32);b=rng.normal(size=len(x)).astype(np.float32)
            self.assertAlmostEqual(float(np.dot(op@a,b)),float(np.dot(a,op.H@b)),places=5)
            np.testing.assert_allclose(op@(op.H@b),b,rtol=2e-6,atol=2e-6)

    def test_library_threshold_convention_matches_known_lasso_solution(self):
        shape=(5,6);yy,xx=np.indices(shape);values=(1+xx+yy).astype(np.float32).ravel()
        ratio=.1;scale=float(np.median(values));truth=dctn((values/scale).reshape(shape),norm='ortho').ravel()
        lam=ratio*np.max(np.abs(truth));solution=np.sign(truth)*np.maximum(np.abs(truth)-lam,0)
        expected=.5*float(np.sum((solution-truth)**2))+lam*float(np.sum(np.abs(solution)))
        _,info=recover(shape,xx.ravel(),yy.ravel(),values,lambda_ratio=ratio,iterations=8)
        self.assertAlmostEqual(info['objective_final'],expected,places=5)
        self.assertLess(info['prox_gradient_relative_norm'],1e-5)

    def test_zero_measurement_residual_produces_no_correction(self):
        prior=np.full((8,9),3.,np.float32);x=np.array([0,4,8]);y=np.array([0,4,7]);values=prior[y,x]
        result,info=recover(prior.shape,x,y,values,prior=prior,iterations=10)
        np.testing.assert_array_equal(result,prior)
        self.assertEqual(info['iterations'],0)
        self.assertEqual(info['correction_rms_m'],0)

    def test_measurements_and_absolute_units_are_preserved(self):
        shape=(9,11);x=np.array([0,5,10,3]);y=np.array([0,4,8,7]);values=np.array([2,3,4,5.],np.float32)
        a,info=recover(shape,x,y,values,iterations=15)
        b,_=recover(shape,x,y,values*100,iterations=15)
        np.testing.assert_array_equal(a[y,x],values)
        np.testing.assert_allclose(b,a*100,rtol=2e-5,atol=2e-5)
        self.assertTrue(np.isfinite(a).all());self.assertTrue((a>=0).all())
        self.assertLessEqual(info['objective_final'],info['objective_initial']+1e-6)

    def test_cuda_matches_cpu_when_available(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA environment required')
        shape=(15,18);rng=np.random.default_rng(42);idx=rng.choice(np.prod(shape),40,replace=False)
        y,x=np.unravel_index(idx,shape);values=rng.uniform(1,10,len(x)).astype(np.float32)
        prior=rng.uniform(1,10,shape).astype(np.float32)
        for base in [None,prior]:
            cpu,a=recover(shape,x,y,values,prior=base,iterations=40)
            gpu,b=recover(shape,x,y,values,prior=base,iterations=40,backend='cuda')
            np.testing.assert_allclose(gpu,cpu,rtol=1e-4,atol=2e-4)
            self.assertAlmostEqual(a['objective_final'],b['objective_final'],places=4)


if __name__=='__main__':unittest.main()
