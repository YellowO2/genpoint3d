"""Step 4: the search in rounds, drawing versions near the best few so far."""

import numpy as np

from genpoint3d.engine.Search import Search


class Rounds:
    def __init__(self, size, search: Search):
        self.search = search
        self.rng = np.random.default_rng(search.seed)
        self.mean, self.sigma = np.zeros(size), np.full(size, 1 / np.sqrt(3))
        self.tried, self.pending = [], []

    def going(self):
        return len(self.tried) < self.search.plays

    def draw(self):
        start = [] if self.tried else [np.zeros(len(self.mean))]
        count = min(self.search.per_round, self.search.plays - len(self.tried) - len(start))
        self.pending = start + [self.mean + self.sigma * self.rng.normal(size=len(self.mean)) for _ in range(count)]
        return [np.clip(z, -self.search.widest, self.search.widest) for z in self.pending]

    def keep(self, gaps):
        self.tried += list(zip(gaps, self.pending))
        kept = np.stack([z for _, z in sorted(self.tried, key=lambda t: t[0])[:self.search.kept]])
        self.mean, self.sigma = kept.mean(0), np.maximum(0.5 * self.sigma + 0.5 * kept.std(0), 1e-6)

    def best(self):
        return np.clip(min(self.tried, key=lambda t: t[0])[1], -self.search.widest, self.search.widest)
