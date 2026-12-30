import unittest
import numpy as np
from algorithms.cmaes import cmaes
from algorithms.bayesian import bayesian
from algorithms.l2o import train_warmstart,predict
from model import TRAIN,BOUNDS

class NewAlgorithms(unittest.TestCase):
    def test_budget_repeatability(self):
        for run in (cmaes,bayesian):
            visited=[]
            def cost(x):
                self.assertTrue(np.all(x>=0) and np.all(x<=1)); visited.append(x.copy()); return float(np.sum((x-.25)**2))
            a=run(cost,np.zeros(3),np.ones(3),evaluations=60,seed=19)
            self.assertEqual(len(visited),60); self.assertEqual(a[2],60); self.assertLess(a[1],.1); self.assertAlmostEqual(a[1],min(np.sum((v-.25)**2) for v in visited))
            b=run(lambda x:float(np.sum((x-.25)**2)),np.zeros(3),np.ones(3),evaluations=60,seed=19)
            np.testing.assert_allclose(a[0],b[0]); self.assertAlmostEqual(a[1],b[1])
    def test_learned(self):
        m=train_warmstart(8,16); x=predict(TRAIN,m); self.assertEqual(m['offline_FEs'],128); self.assertTrue(np.all(x>=BOUNDS[:,0]) and np.all(x<=BOUNDS[:,1]))
