import unittest
import numpy as np
from model import BASELINE, TRAIN, VALIDATION, simulate, metrics, objectives, weighted_score
from algorithms.engines import Evaluator

class ModelTests(unittest.TestCase):
    def test_invariants(self):
        for s in (TRAIN,VALIDATION):
            d=simulate(BASELINE,s); p=s.plant
            self.assertTrue(np.isfinite(d).all())
            self.assertTrue(np.all(d[:,4]>=p.fmin-1e-9))
            self.assertTrue(np.all(d[:,4]<=p.fmax+1e-9))
            self.assertLessEqual(np.abs(np.diff(d[:,4])).max(),p.slew*p.dt+1e-9)
            self.assertTrue(np.all(d[:,2]>=0))
            self.assertTrue(np.all(d[:,2]<=p.qmax+1e-9))
            delay=int(p.delay/p.dt)
            if delay:
                np.testing.assert_allclose(d[delay:,3],d[:-delay,2])
                np.testing.assert_allclose(d[:delay,3],0)
            else: np.testing.assert_allclose(d[:,3],d[:,2])
            self.assertGreaterEqual(weighted_score(objectives(BASELINE,s)),0)
    def test_current_timing(self):
        from dataclasses import replace
        for s in (TRAIN, VALIDATION):
            self.assertEqual(s.plant.delay,.5)
            self.assertEqual(s.plant.dt,.5)
            self.assertEqual(len(simulate(BASELINE,s)),7201)
        s=replace(TRAIN,plant=replace(TRAIN.plant,delay=0.))
        d=simulate(BASELINE,s); np.testing.assert_allclose(d[:,3],d[:,2])
    def test_zero_controller(self):
        d=simulate([0,0,0]); np.testing.assert_allclose(d[:,2],0)
        self.assertAlmostEqual(metrics(d)['MAE'],90.)
        self.assertAlmostEqual(metrics(d)['TV_Hz'],0.)
    def test_repeatability_and_budget(self):
        np.testing.assert_array_equal(simulate(BASELINE),simulate(BASELINE))
        e=Evaluator(1); e.evaluate(BASELINE); self.assertEqual(e.calls,1)
        with self.assertRaises(RuntimeError): e.evaluate(BASELINE)

if __name__=='__main__': unittest.main()
