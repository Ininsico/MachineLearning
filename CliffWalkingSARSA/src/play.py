"""Run a learned CliffWalking policy and print the route.

Run from the project directory:

    python -m src.play --agent sarsa
"""

import argparse

import joblib
import numpy as np

from .agents import TabularAgent
from .config import N_ACTIONS, N_STATES, RESULTS_DIR
from .env import decode_state, make_env


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Play one greedy CliffWalking episode.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "q_tables.joblib"),
        help="Path to the trained Q-table bundle.",
    )
    parser.add_argument(
        "--agent", choices=["q_learning", "sarsa"], default="sarsa"
    )
    return parser.parse_args(argv)


def run(args) -> list:
    bundle = joblib.load(args.model)
    agent = TabularAgent(N_STATES, N_ACTIONS)
    agent.q_table = np.asarray(bundle[args.agent])
    env = make_env()
    state, _ = env.reset()
    path = [decode_state(state)]
    terminated = False
    truncated = False
    while not (terminated or truncated):
        state, _, terminated, truncated, _ = env.step(agent.greedy_action(state))
        path.append(decode_state(state))
    print(
        f"{args.agent} route:",
        " -> ".join(f"({row},{col})" for row, col in path),
    )
    print(f"Reached goal: {terminated} | steps: {len(path) - 1}")
    return path


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
