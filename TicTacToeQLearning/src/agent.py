"""Tabular Q-learning agent for tic-tac-toe."""

import numpy as np


class TicTacToeAgent:
    def __init__(
        self,
        learning_rate: float = 0.2,
        gamma: float = 0.9,
        epsilon: float = 0.1,
        seed: int = 42,
    ):
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q_table = {}

    def q_values(self, board):
        key = tuple(board)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(9)
        return self.q_table[key]

    def select_action(self, board, legal_actions, epsilon=None):
        rate = self.epsilon if epsilon is None else epsilon
        if self.rng.random() < rate:
            return int(self.rng.choice(list(legal_actions)))
        return self.greedy_action(board, legal_actions)

    def greedy_action(self, board, legal_actions):
        values = self.q_values(board)
        masked = np.full(9, -np.inf)
        legal = list(legal_actions)
        masked[legal] = values[legal]
        return int(np.argmax(masked))

    def update(self, board, action, reward, next_board, next_legal, terminal):
        values = self.q_values(board)
        if terminal:
            target = reward
        else:
            next_values = self.q_values(next_board)
            target = reward + self.gamma * float(
                np.max(next_values[list(next_legal)])
            )
        values[action] += self.learning_rate * (target - values[action])
