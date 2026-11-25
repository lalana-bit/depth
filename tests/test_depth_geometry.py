import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import runtime
import numpy as np
from depth_geometry import pixel_rays, radial_to_z, z_factor, matrices, reprojection_error


class GeometryChecks(unittest.TestCase):
    def test_off_axis_345_and_invalid_preservation(self):
        # At left pixel u=-.5: q=(-3,0,-4); radial 5 must become Z=4.
        m = np.diag([6., 1., -4.])
        z, valid = radial_to_z(np.array([[5., np.nan]]), m)
        self.assertAlmostEqual(float(z[0, 0]), 4.)
        self.assertTrue(np.isnan(z[0, 1]))
        a = np.array([[0., -1., np.inf, np.nan]])
        b, ok = radial_to_z(a, m)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(ok.any())

    def test_frontoparallel_plane_with_tilt_shift(self):
        # q_z depends on pixel position, so using 1/norm(q) is wrong here.
        m = np.array([[.65, 0, .03], [0, .43, -.06], [.04, -.22, -1.12]])
        q = pixel_rays(m, (13, 17))
        radial = 7 * np.linalg.norm(q, axis=-1) / -q[..., 2]
        z, _ = radial_to_z(radial, m)
        np.testing.assert_allclose(z, 7, atol=5e-7)
        self.assertGreater(np.ptp(radial), .5)

    def test_official_projection_and_pixel_centres(self):
        for scene in ['ai_001_001', 'ai_024_001', 'ai_035_004', 'ai_047_003']:
            ray, proj, shape = matrices(scene)
            self.assertLess(reprojection_error(ray, proj, shape), 1e-8)
        ray, _, shape = matrices('ai_001_001')
        self.assertLess(z_factor(ray, shape)[0, 0], .82)

    def test_refuse_radial_manifest(self):
        import z_data
        with self.assertRaises(ValueError):
            z_data.load({'depth_definition': 'euclidean_range'})


if __name__ == '__main__':
    unittest.main()
