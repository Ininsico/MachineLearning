"""Train a tic-tac-toe agent against a random opponent.

Run from the project directory:

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .agent import TicTacToeAgent
from .config import (
    DEFAULT_SEED,
    EPISODES,
    EVAL_EPISODES,
    GAMMA,
    LEARNING_RATE,
    RESULTS_DIR,
    WINDOW,
)
from .env import EMPTY_BOARD, available_moves, is_draw, play_move, winner

PLOT_DPI = 150


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train tic-tac-toe Q-learning.")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


def train_episode(agent, rng, epsilon):
    board = EMPTY_BOARD
    while True:
        state = board
        legal = available_moves(board)
        action = agent.select_action(board, legal, epsilon=epsilon)
        board = play_move(board, action, "X")
        if winner(board) == "X":
            agent.update(state, action, 1.0, None, None, True)
            return "win"
        if is_draw(board):
            agent.update(state, action, 0.0, None, None, True)
            return "draw"

        opponent = int(rng.choice(available_moves(board)))
        board = play_move(board, opponent, "O")
        if winner(board) == "O":
            agent.update(state, action, -1.0, None, None, True)
            return "loss"
        if is_draw(board):
            agent.update(state, action, 0.0, None, None, True)
            return "draw"

        agent.update(
            state, action, 0.0, board, available_moves(board), terminal=False
        )


def evaluate(agent, episodes, seed):
    rng = np.random.default_rng(seed)
    counts = {"win": 0, "draw": 0, "loss": 0}
    for _ in range(episodes):
        board = EMPTY_BOARD
        while True:
            action = agent.greedy_action(board, available_moves(board))
            board = play_move(board, action, "X")
            if winner(board) == "X":
                counts["win"] += 1
                break
            if is_draw(board):
                counts["draw"] += 1
                break
            opponent = int(rng.choice(available_moves(board)))
            board = play_move(board, opponent, "O")
            if winner(board) == "O":
                counts["loss"] += 1
                break
            if is_draw(board):
                counts["draw"] += 1
                break
    rates = {
        "win_rate": counts["win"] / episodes,
        "draw_rate": counts["draw"] / episodes,
        "loss_rate": counts["loss"] / episodes,
    }
    rates["score_rate"] = rates["win_rate"] + 0.5 * rates["draw_rate"]
    return rates


def outcome_windows(outcomes, window):
    windows = []
    for start in range(0, len(outcomes), window):
        chunk = outcomes[start : start + window]
        if not chunk:
            continue
        windows.append(
            {
                "episode": start + len(chunk),
                "win_rate": chunk.count("win") / len(chunk),
                "draw_rate": chunk.count("draw") / len(chunk),
                "loss_rate": chunk.count("loss") / len(chunk),
            }
        )
    return windows


def plot_outcomes(windows, path):
    episodes = [row["episode"] for row in windows]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(episodes, [row["win_rate"] for row in windows], label="win", color="#3b6ea5")
    ax.plot(episodes, [row["draw_rate"] for row in windows], label="draw", color="#e0a33e")
    ax.plot(episodes, [row["loss_rate"] for row in windows], label="loss", color="#c8553d")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Rate")
    ax.set_title("Training outcomes vs random opponent (windows of 1,000)")
    ax.legend()
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    agent = TicTacToeAgent(
        learning_rate=LEARNING_RATE, gamma=GAMMA, seed=args.seed
    )
    rng = np.random.default_rng(args.seed)
    outcomes = []
    for episode in range(args.episodes):
        epsilon = max(0.05, 0.9 * (1.0 - episode / args.episodes))
        outcomes.append(train_episode(agent, rng, epsilon))

    evaluation = evaluate(agent, args.eval_episodes, seed=args.seed + 1)
    windows = outcome_windows(outcomes, WINDOW)

    bundle = {
        "q_table": agent.q_table,
        "learning_rate": LEARNING_RATE,
        "gamma": GAMMA,
        "episodes": args.episodes,
    }
    bundle_path = model_dir / "q_table.joblib"
    joblib.dump(bundle, bundle_path)

    metrics = {
        "training": {
            "episodes": args.episodes,
            "final_epsilon": 0.05,
            "states_learned": int(len(agent.q_table)),
            "outcome_windows": windows,
        },
        "evaluation": {"episodes": args.eval_episodes, **evaluation},
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_outcomes(windows, figure_dir / "training_outcomes.png")

    print(f"Episodes: {args.episodes:,} | states learned: {len(agent.q_table):,}")
    print(
        f"Evaluation vs random ({args.eval_episodes:,} games): "
        f"win {evaluation['win_rate']:.1%} | draw {evaluation['draw_rate']:.1%} | "
        f"loss {evaluation['loss_rate']:.1%} | score {evaluation['score_rate']:.1%}"
    )
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
