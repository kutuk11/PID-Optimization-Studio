"""NSGA-II: SBX, polinom mutasyon ve elitist seçim."""
import numpy as np


def sort_fronts(values):
    # Baskınlık: her amaçta en az eşit, en az bir amaçta daha iyi.
    f = np.asarray(values, float)
    dominates = np.all(f[:, None] <= f[None, :], axis=2) & np.any(f[:, None] < f[None, :], axis=2)
    count = dominates.sum(axis=0)
    front = np.flatnonzero(count == 0)
    fronts = []
    while front.size:
        fronts.append(front)
        count[front] = -1
        count -= dominates[front].sum(axis=0)
        front = np.flatnonzero(count == 0)
    return fronts


def crowding(values):
    f = np.asarray(values, float)
    n = len(f)
    if n <= 2:
        return np.full(n, np.inf)
    dist = np.zeros(n)
    for j in range(f.shape[1]):
        order = np.argsort(f[:, j], kind='stable')
        v = f[order, j]
        span = v[-1] - v[0]
        if span == 0:
            continue
        dist[order[[0, -1]]] = np.inf
        dist[order[1:-1]] += (v[2:] - v[:-2]) / span
    return dist


def ranks_and_distances(values):
    rank = np.empty(len(values), dtype=int)
    dist = np.zeros(len(values))
    for i, front in enumerate(sort_fronts(values)):
        rank[front] = i
        dist[front] = crowding(values[front])
    return rank, dist


def tournament(rng, rank, dist):
    a, b = rng.choice(len(rank), 2, replace=False)
    if rank[a] != rank[b]:
        return a if rank[a] < rank[b] else b
    if dist[a] != dist[b]:
        return a if dist[a] > dist[b] else b
    return a if rng.random() < .5 else b


def sbx(rng, a, b, lower, upper, eta, probability):
    c, d = a.copy(), b.copy()
    if rng.random() >= probability:
        return c, d
    for j in range(len(a)):
        if rng.random() >= .5 or abs(a[j]-b[j]) <= 1e-14:
            continue
        x, y = sorted((a[j], b[j]))
        delta = y - x
        u = rng.random()
        beta = 1 + 2 * (x - lower[j]) / delta
        alpha = 2 - beta ** (-(eta + 1))
        q = (u*alpha)**(1/(eta+1)) if u <= 1/alpha else (1/(2-u*alpha))**(1/(eta+1))
        c[j] = .5 * (x + y - q*delta)
        beta = 1 + 2 * (upper[j] - y) / delta
        alpha = 2 - beta ** (-(eta + 1))
        q = (u*alpha)**(1/(eta+1)) if u <= 1/alpha else (1/(2-u*alpha))**(1/(eta+1))
        d[j] = .5 * (x + y + q*delta)
        if rng.random() < .5:
            c[j], d[j] = d[j], c[j]
    return np.clip(c, lower, upper), np.clip(d, lower, upper)


def mutate(rng, child, lower, upper, eta, probability):
    # Sınırlara yakınken mutasyon adımını küçült.
    child = child.copy()
    for j in range(len(child)):
        if rng.random() >= probability:
            continue
        width = upper[j] - lower[j]
        d1 = (child[j] - lower[j]) / width
        d2 = (upper[j] - child[j]) / width
        u = rng.random()
        if u < .5:
            v = 2*u + (1-2*u)*(1-d1)**(eta+1)
            delta = v**(1/(eta+1)) - 1
        else:
            v = 2*(1-u) + 2*(u-.5)*(1-d2)**(eta+1)
            delta = 1 - v**(1/(eta+1))
        child[j] += delta*width
    return np.clip(child, lower, upper)


def nsga2(cost, lower, upper, *, evaluations=1800, population_size=60,
          crossover=.9, eta_c=20., eta_m=20., mutation=None, seed=42):
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.ndim != 1 or lower.shape != upper.shape or not lower.size or not np.isfinite([lower, upper]).all() or np.any(lower >= upper):
        raise ValueError('Geçersiz sınırlar')
    mutation = 1 / lower.size if mutation is None else mutation
    if population_size < 2 or evaluations < population_size or not 0 <= crossover <= 1 or not 0 <= mutation <= 1 or eta_c <= 0 or eta_m <= 0:
        raise ValueError('Geçersiz NSGA-II ayarları')
    rng = np.random.default_rng(seed)
    pop = rng.uniform(lower, upper, (population_size, lower.size))
    values = np.array([cost(x) for x in pop], float)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError('En az iki sonlu amaç gerekli')
    calls = len(pop)
    while calls < evaluations:
        rank, dist = ranks_and_distances(values)
        children = []
        n = min(population_size, evaluations - calls)
        while len(children) < n:
            a, b = (pop[tournament(rng, rank, dist)] for _ in range(2))
            for c in sbx(rng, a, b, lower, upper, eta_c, crossover):
                if len(children) < n:
                    children.append(mutate(rng, c, lower, upper, eta_m, mutation))
        children = np.asarray(children)
        f = np.array([cost(x) for x in children], float)
        if f.shape != (n, values.shape[1]) or not np.isfinite(f).all():
            raise ValueError('Geçersiz amaç değeri')
        calls += n
        pool = np.vstack((pop, children))
        scores = np.vstack((values, f))
        keep = []
        # Önce Pareto sırası, son cephede kalabalıklık uzaklığı.
        for front in sort_fronts(scores):
            remaining = population_size - len(keep)
            if len(front) <= remaining:
                keep.extend(front)
            else:
                shuffled = rng.permutation(front)
                dist = crowding(scores[shuffled])
                keep.extend(shuffled[np.argsort(-dist, kind='stable')[:remaining]])
                break
            if len(keep) == population_size:
                break
        pop, values = pool[keep], scores[keep]
    front = sort_fronts(values)[0]
    return pop[front].copy(), values[front].copy(), calls
