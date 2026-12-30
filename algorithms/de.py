"""Diferansiyel Gelişim: DE/rand/1/bin uygulaması."""
import numpy as np

def differential_evolution(cost, lower, upper, *, evaluations=1800, population_size=60,
            factor=0.7, crossover=0.9, seed=42):
    """DE/rand/1/bin: skaler minimizasyon ve eşzamanlı nesil güncellemesi."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.ndim != 1 or lower.shape != upper.shape or not lower.size or not np.all(np.isfinite([lower, upper])) or np.any(lower >= upper):
        raise ValueError('Geçersiz arama sınırları')
    if population_size < 4 or evaluations < population_size or not 0 < factor <= 2 or not 0 <= crossover <= 1:
        raise ValueError('Geçersiz DE ayarları')
    rng = np.random.default_rng(seed)
    pop = rng.uniform(lower, upper, (population_size, lower.size))
    scores = np.array([float(cost(x)) for x in pop])
    calls = population_size
    history = [float(np.min(scores))]
    while calls < evaluations:
        next_pop, next_scores = pop.copy(), scores.copy()
        for i in range(min(population_size, evaluations - calls)):
            pool = np.delete(np.arange(population_size), i)
            a, b, c = rng.choice(pool, size=3, replace=False)
            donor = np.clip(pop[a] + factor * (pop[b] - pop[c]), lower, upper)
            mask = rng.random(lower.size) < crossover
            mask[rng.integers(lower.size)] = True
            trial = np.where(mask, donor, pop[i])
            value = float(cost(trial))
            calls += 1
            if value <= scores[i]:
                next_pop[i], next_scores[i] = trial, value
        pop, scores = next_pop, next_scores
        history.append(float(np.min(scores)))
    i = int(np.argmin(scores))
    return pop[i].copy(), float(scores[i]), calls, np.asarray(history)

