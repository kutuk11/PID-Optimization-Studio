import unittest
import numpy as np
from algorithms.de import differential_evolution
from algorithms.nsga2 import nsga2, sort_fronts, crowding


class AlgorithmTests(unittest.TestCase):
    def test_de_budget(self):
        seen=[]
        def cost(x):
            self.assertTrue(np.all(np.abs(x)<=5))
            seen.append(float(x@x)); return seen[-1]
        x, f, calls, history=differential_evolution(cost, [-5]*3, [5]*3, evaluations=1201, seed=42)
        self.assertEqual(calls, len(seen)); self.assertEqual(calls, 1201)
        self.assertEqual(f, min(seen)); self.assertLess(f,.1)
        self.assertTrue(np.all(np.diff(history)<=0))
    def test_fronts(self):
        f=np.array([[0,2],[1,1],[2,0],[2,2],[3,3],[1,1]])
        self.assertEqual([set(a) for a in sort_fronts(f)],[{0,1,2,5},{3},{4}])
        np.testing.assert_allclose(crowding(f[:3]),[np.inf,2,np.inf])
    def test_nsga_budget_and_repeatability(self):
        seen=[]
        def cost(x):
            self.assertTrue(np.all((x>=0)&(x<=1)))
            seen.append(x.copy()); return [x[0]**2,(1-x[0])**2+x[1]**2]
        kwargs=dict(evaluations=481,population_size=30,seed=42)
        x,f,n=nsga2(cost,[0,0],[1,1],**kwargs)
        self.assertEqual(n,481); self.assertEqual(len(seen),n)
        self.assertEqual(len(sort_fronts(f)),1)
        self.assertTrue(all(any(np.array_equal(a,b) for b in seen) for a in x))
        self.assertLess(f[:,0].min(),.05); self.assertLess(f[:,1].min(),.05)
        seen.clear(); xx,ff,nn=nsga2(cost,[0,0],[1,1],**kwargs)
        np.testing.assert_array_equal(x,xx); np.testing.assert_array_equal(f,ff)

if __name__=='__main__': unittest.main()
