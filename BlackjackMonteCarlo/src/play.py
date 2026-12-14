"""Play one Blackjack hand with the trained Monte Carlo agent.

Run from the project directory:

    python -m src.play
"""

import argparse

import joblib

from .agent import MonteCarloAgent
from .config import RESULTS_DIR
from .env import make_env


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Play one Blackjack hand.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "q_table.joblib"),
        help="Path to the trained Q-table bundle.",
    )
    return parser.parse_args(argv)


def run(args) -> float:
    bundle = joblib.load(args.model)
    agent = MonteCarloAgent()
    agent.q_table = bundle["q_table"]
    env = make_env()
    state, _ = env.reset()
    done = False
    reward = 0.0
    print(f"Start: player {state[0]} vs dealer {state[1]} (usable ace {state[2]})")
    while not done:
        action = agent.greedy_action(state)
        label = "hit" if action == 1 else "stick"
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        print(f"{label:5s} -> player {state[0]} vs dealer {state[1]}")
    print(f"Reward: {reward:+.0f}")
    return reward


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
