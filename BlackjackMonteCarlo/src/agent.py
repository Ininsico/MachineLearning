"""Tabular Monte Carlo control with epsilon-soft policies."""

import numpy as np


class MonteCarloAgent:
    """Every-visit Monte Carlo control for the gymnasium Blackjack task."""

    def __init__(self, epsilon: float = 0.1, seed: int = 42):
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q_table = {}
        self.counts = {}

    def q_values(self, state):
        key = tuple(int(part) for part in state)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(2)
        return self.q_table[key]

    def select_action(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(2))
        return self.greedy_action(state)

    def greedy_action(self, state):
        return int(np.argmax(self.q_values(state)))

    def update_episode(self, trajectory, reward):
        for state, action in trajectory:
            key = (tuple(int(part) for part in state), int(action))
            self.counts[key] = self.counts.get(key, 0) + 1
            values = self.q_values(state)
            values[action] += (reward - values[action]) / self.counts[key]
