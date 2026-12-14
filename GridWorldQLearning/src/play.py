"""Run the learned grid-world policy and print the route.

Run from the project directory:

    python -m src.play
"""

import argparse

import joblib
import numpy as np

from .config import RESULTS_DIR
from .env import GridWorld


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Play one greedy grid-world episode.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "q_table.joblib"),
        help="Path to the trained Q-table bundle.",
    )
    return parser.parse_args(argv)


def run(args) -> list:
    bundle = joblib.load(args.model)
    env = GridWorld(
        size=bundle["grid_size"], obstacles=[tuple(x) for x in bundle["obstacles"]]
    )
    q_table = bundle["q_table"]
    state = env.reset()
    path = [env.position]
    done = False
    while not done:
        action = int(np.argmax(q_table[state]))
        state, _, done = env.step(action)
        path.append(env.position)
    success = env.position == env.goal
    print("Route:", " -> ".join(f"({row},{col})" for row, col in path))
    print(f"Success: {success} | steps: {len(path) - 1}")
    return path


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
