"""Bernoulli multi-armed bandit environment."""

import numpy as np

ARM_PROBABILITIES = np.array(
    [0.25, 0.55, 0.45, 0.70, 0.35, 0.60, 0.50, 0.40, 0.65, 0.30]
)


class BernoulliBandit:
    def __init__(self, probabilities=ARM_PROBABILITIES, seed=42):
        self.probabilities = np.asarray(probabilities, dtype=float)
        self.n_arms = len(self.probabilities)
        self.optimal_arm = int(np.argmax(self.probabilities))
        self.optimal_value = float(np.max(self.probabilities))
        self.rng = np.random.default_rng(seed)

    def pull(self, arm):
        return int(self.rng.random() < self.probabilities[int(arm)])
