"""Pompa modeli, bütçe sayacı ve algoritma bağlantıları."""
import numpy as np
from scipy.optimize import differential_evolution
from model import TRAIN, BOUNDS, objectives, weighted_score


class Evaluator:
    def __init__(self, budget, scenario=TRAIN, progress=None, multi=False):
        self.scenario, self.budget = scenario, budget
        self.calls, self.history, self.best = 0, [], float('inf')
        self.progress, self.multi = progress, multi
        self.front = np.empty((0, 2))
        self.interval = max(1, budget // 120)

    def evaluate(self, x):
        if self.calls >= self.budget:
            raise RuntimeError('FEs bütçesi aşıldı')
        f = objectives(x, self.scenario)
        self.calls += 1
        self.best = min(self.best, weighted_score(f))
        self.history.append(self.best)
        if self.multi and self.progress is not None:
            # Canlı cephe: şu ana kadar değerlendirilen tüm baskın olmayan noktalar.
            if not np.any(np.all(self.front <= f, axis=1)):
                self.front = self.front[~np.all(f <= self.front, axis=1)]
                self.front = np.vstack((self.front, f))
        if self.progress is not None and (self.calls == 1 or self.calls % self.interval == 0 or self.calls == self.budget):
            self.progress(dict(fes=self.calls, budget=self.budget, best=self.best,
                               front=self.front.tolist() if self.multi else []))
        return f


def de_reference(seed, budget, scenario=TRAIN, *, population=60, factor=.7, crossover=.9, progress=None):
    ev = Evaluator(budget, scenario, progress)
    rng = np.random.default_rng(seed)
    initial = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], (population, len(BOUNDS)))
    res = differential_evolution(lambda x: weighted_score(ev.evaluate(x)), BOUNDS,
        strategy='rand1bin', init=initial, maxiter=budget//population-1,
        mutation=factor, recombination=crossover, polish=False, tol=0, atol=-1,
        seed=seed, updating='deferred')
    if ev.calls != res.nfev:
        raise RuntimeError('FEs uyuşmazlığı')
    return res.x, ev


def de_numpy(seed, budget, scenario=TRAIN, *, population=60, factor=.7, crossover=.9, progress=None):
    from algorithms.de import differential_evolution as run_de
    ev = Evaluator(budget, scenario, progress)
    x, _, calls, _ = run_de(lambda x: weighted_score(ev.evaluate(x)), BOUNDS[:, 0], BOUNDS[:, 1],
        evaluations=budget, population_size=population, factor=factor, crossover=crossover, seed=seed)
    if calls != ev.calls or calls != budget:
        raise RuntimeError('FEs uyuşmazlığı')
    return x, ev


def nsga_reference(seed, budget, scenario=TRAIN, *, population=60, crossover=.9, eta_c=20., eta_m=20., mutation=1/3, progress=None):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize
    ev = Evaluator(budget, scenario, progress, multi=True)
    class Problem(ElementwiseProblem):
        def __init__(self): super().__init__(n_var=3, n_obj=2, xl=BOUNDS[:,0], xu=BOUNDS[:,1])
        def _evaluate(self, x, out, *args, **kwargs): out['F'] = ev.evaluate(x)
    # Tekrarlanan adayları da say; her nesil tam popülasyon kadar FEs.
    engine = NSGA2(pop_size=population, crossover=SBX(prob=crossover, eta=eta_c, prob_var=.5),
                   mutation=PM(prob=1., prob_var=mutation, eta=eta_m), eliminate_duplicates=False)
    result = minimize(Problem(), engine, ('n_eval', budget), seed=seed, verbose=False)
    if ev.calls != result.algorithm.evaluator.n_eval:
        raise RuntimeError('FEs uyuşmazlığı')
    return np.atleast_2d(result.X), np.atleast_2d(result.F), ev


def sample_reference(seed, budget, scenario=TRAIN, *, progress=None):
    rng = np.random.default_rng(seed); ev = Evaluator(budget, scenario, progress, multi=True)
    x = rng.uniform(BOUNDS[:,0], BOUNDS[:,1], size=(budget,3)); f = np.array([ev.evaluate(a) for a in x])
    order = np.lexsort((f[:,1],f[:,0])); keep=[]; best=np.inf
    for i in order:
        if f[i,1] < best: keep.append(i); best=f[i,1]
    return x[keep], f[keep], ev


def nsga_numpy(seed, budget, scenario=TRAIN, *, population=60, crossover=.9, eta_c=20., eta_m=20., mutation=1/3, progress=None):
    from algorithms.nsga2 import nsga2
    ev = Evaluator(budget, scenario, progress, multi=True)
    x, f, calls = nsga2(ev.evaluate, BOUNDS[:,0], BOUNDS[:,1], evaluations=budget, population_size=population,
                       crossover=crossover, eta_c=eta_c, eta_m=eta_m, mutation=mutation, seed=seed)
    if calls != ev.calls or calls != budget:
        raise RuntimeError('FEs uyuşmazlığı')
    return x, f, ev
