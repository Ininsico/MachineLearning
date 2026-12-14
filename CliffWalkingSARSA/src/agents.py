"""Tabular Q-learning and SARSA agents."""

import numpy as np


class TabularAgent:
    def __init__(
        self,
        n_states: int = 48,
        n_actions: int = 4,
        learning_rate: float = 0.5,
        gamma: float = 1.0,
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
        return self.greedy_action(state)

    def greedy_action(self, state):
        return int(np.argmax(self.q_table[state]))

    def update_q_learning(self, state, action, reward, next_state, terminal):
        target = reward if terminal else reward + self.gamma * np.max(
            self.q_table[next_state]
        )
        self.q_table[state, action] += self.learning_rate * (
            target - self.q_table[state, action]
        )

    def update_sarsa(
        self, state, action, reward, next_state, next_action, terminal
    ):
        target = (
            reward
            if terminal
            else reward + self.gamma * self.q_table[next_state, next_action]
        )
        self.q_table[state, action] += self.learning_rate * (
            target - self.q_table[state, action]
        )
