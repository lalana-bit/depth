"""Checks for fixed budgets, edge guidance and unbiased held-out scoring."""
import unittest
import csv
import tempfile
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sample import select_points, evaluate, write_report, STRATEGIES


class SamplingTests(unittest.TestCase):
    def test_fixed_budget_even_with_large_invalid_region(self):
        valid = np.ones((80, 120), dtype=bool)
        valid[:45] = False
        edges = np.zeros_like(valid)
        edges[50:55] = True
        for name in STRATEGIES:
            points, _ = select_points(valid, 100, name, np.random.default_rng(42), edges)
            self.assertEqual(len(points), 100)
            self.assertEqual(len(np.unique(points)), 100)
            self.assertTrue(np.all(valid.flat[points]))

    def test_guidance_reserves_edge_budget(self):
        valid = np.ones((80,120), dtype=bool)
        edges = np.zeros_like(valid)
        edges[:, 50:60] = True
        points, _ = select_points(valid,100,'edge_guided',np.random.default_rng(42),edges)
        self.assertGreaterEqual(int(edges.flat[points].sum()),30)
        # With a constant RGB image, no edge is detected: still return 100 real pixels.
        points, _ = select_points(valid,100,'edge_guided',np.random.default_rng(42),np.zeros_like(valid))
        self.assertEqual(len(np.unique(points)),100)

    def test_common_held_out_pixels_and_zero_error_for_flat_depth(self):
        valid = np.ones((40,48),dtype=bool)
        depth = np.full(valid.shape,3.0,dtype=np.float32)
        empty_edges = np.zeros_like(valid)
        selections = {s:select_points(valid,20,s,np.random.default_rng(42),empty_edges)[0] for s in STRATEGIES}
        scores = evaluate(depth,valid,empty_edges,empty_edges,selections)
        query = np.zeros_like(valid)
        query[4::8,4::8] = True
        for points in selections.values(): query.flat[points] = False
        for score in scores.values():
            self.assertEqual(score['eval_pixels'],int(query.sum()))
            self.assertEqual(score['nn_mae_m'],0)
            self.assertEqual(score['nn_rmse_m'],0)
            self.assertEqual(score['nn_absrel_pct'],0)

    def test_scene_averages_do_not_favour_scenes_with_more_frames(self):
        metrics=['coverage_mean_px','coverage_p95_px','rgb_edge_sample_pct','nn_mae_m',
                 'nn_rmse_m','nn_absrel_pct','nn_depth_edge_mae_m']
        records=[]
        for dataset in ['hypersim','vkitti']:
            for count in [100,500,2000]:
                for strategy in STRATEGIES:
                    for scene,frames,value in [('many_frames',20,1.),('few_frames',5,3.)]:
                        records.extend(dict(dataset=dataset,scene=scene,points=count,strategy=strategy,
                                            **{m:value for m in metrics}) for _ in range(frames))
        with tempfile.TemporaryDirectory() as directory:
            averages=write_report(records,Path(directory))
            self.assertTrue(all(r['nn_mae_m']==2 for r in averages))
            self.assertTrue(all(r['scenes']==2 and r['frames']==25 for r in averages))


if __name__=='__main__':
    unittest.main()
