import unittest
from unittest.mock import patch
import numpy as np
from algorithms.engines import Evaluator, de_numpy, nsga_numpy, de_reference
from algorithms.nsga2 import sort_fronts


class ProgressTests(unittest.TestCase):
    def test_archive(self):
        points = [[3,3],[1,4],[2,2],[2,2],[1,1],[0,4]]
        events = []
        with patch('algorithms.engines.objectives', side_effect=map(np.array,points)):
            ev=Evaluator(len(points), progress=events.append, multi=True)
            for _ in points: ev.evaluate(None)
        self.assertEqual(events[-1]['fes'], len(points))
        self.assertEqual({tuple(x) for x in events[-1]['front']}, {(1,1),(0,4)})
        self.assertTrue(all(a['best']>=b['best'] for a,b in zip(events,events[1:])))

    def test_custom_settings(self):
        events=[]
        _,ev=de_numpy(42,120,population=30,factor=.65,crossover=.8,progress=events.append)
        self.assertEqual(ev.calls,120)
        self.assertEqual(events[-1]['fes'],120)
        self.assertEqual(events[-1]['best'],ev.history[-1])
        events.clear()
        _,f,ev=nsga_numpy(42,120,population=30,crossover=.85,eta_c=15,eta_m=25,mutation=.25,progress=events.append)
        self.assertEqual(ev.calls,120)
        self.assertEqual(len(sort_fronts(f)),1)
        self.assertEqual(len(sort_fronts(np.array(events[-1]['front']))),1)

    def test_scipy_population(self):
        _,ev=de_reference(42,120,population=20,factor=.65,crossover=.8)
        self.assertEqual(ev.calls,120)
