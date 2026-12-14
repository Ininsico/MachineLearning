"""Tabular Q-learning agent."""

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        learning_rate: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        seed: int = 42,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((n_states, n_actions))

    def act(self, state, epsilon=None):
        rate = self.epsilon if epsilon is None else epsilon
        if self.rng.random() < rate:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_table[state]))

    def greedy_action(self, state):
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, terminal):
        target = reward if terminal else reward + self.gamma * np.max(
            self.q_table[next_state]
        )
        self.q_table[state, action] += self.learning_rate * (
            target - self.q_table[state, action]
        )
