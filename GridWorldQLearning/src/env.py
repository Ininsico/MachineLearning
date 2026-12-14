"""A small deterministic grid world for tabular Q-learning."""

from .config import GRID_SIZE, MAX_STEPS, OBSTACLES

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_NAMES = ["up", "right", "down", "left"]


class GridWorld:
    def __init__(self, size=GRID_SIZE, obstacles=None, max_steps=MAX_STEPS):
        self.size = size
        self.obstacles = set(OBSTACLES if obstacles is None else obstacles)
        self.max_steps = max_steps
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.n_states = size * size
        self.n_actions = len(ACTIONS)
        self.reset()

    def reset(self):
        self.position = self.start
        self.steps = 0
        return self.encode(self.position)

    def encode(self, position):
        return int(position[0]) * self.size + int(position[1])

    def decode(self, state):
        return divmod(int(state), self.size)

    def is_terminal(self):
        return self.position == self.goal or self.steps >= self.max_steps

    def step(self, action):
        if self.is_terminal():
            raise RuntimeError("step() called on a terminal state")
        row, col = self.position
        d_row, d_col = ACTIONS[int(action)]
        candidate = (row + d_row, col + d_col)
        if (
            0 <= candidate[0] < self.size
            and 0 <= candidate[1] < self.size
            and candidate not in self.obstacles
        ):
            self.position = candidate
        self.steps += 1
        done = self.is_terminal()
        reward = 1.0 if self.position == self.goal else -0.01
        return self.encode(self.position), reward, done
