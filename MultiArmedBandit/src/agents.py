"""Bandit agents: epsilon-greedy, UCB1, and Thompson sampling."""

import numpy as np


class EpsilonGreedy:
    def __init__(self, n_arms, epsilon=0.1, seed=42):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)

    def select(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.values))

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class UCB1:
    def __init__(self, n_arms, exploration=2.0, seed=42):
        self.n_arms = n_arms
        self.exploration = exploration
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(n_arms)
        self.sums = np.zeros(n_arms)
        self.total = 0

    def select(self):
        untried = np.flatnonzero(self.counts == 0)
        if len(untried) > 0:
            return int(self.rng.choice(untried))
        means = self.sums / self.counts
        bonuses = self.exploration * np.sqrt(
            np.log(self.total) / self.counts
        )
        return int(np.argmax(means + bonuses))

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.sums[arm] += reward
        self.total += 1


class ThompsonSampling:
    def __init__(self, n_arms, seed=42):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.alpha = np.ones(n_arms)
        self.beta = np.ones(n_arms)

    def select(self):
        samples = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, arm, reward):
        self.alpha[arm] += reward
        self.beta[arm] += 1 - reward
