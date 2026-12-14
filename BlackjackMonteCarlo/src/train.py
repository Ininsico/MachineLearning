"""Train a Monte Carlo Blackjack agent.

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

from .agent import MonteCarloAgent
from .config import (
    DEFAULT_SEED,
    EPSILON,
    EPISODES,
    EVAL_EPISODES,
    RESULTS_DIR,
    WINDOW,
)
from .env import make_env

PLOT_DPI = 150


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Monte Carlo Blackjack.")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--epsilon", type=float, default=EPSILON)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


def evaluate_policy(agent, env, episodes):
    wins = draws = losses = 0
    total_reward = 0.0
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        reward = 0.0
        while not done:
            action = agent.greedy_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        total_reward += reward
        wins += int(reward > 0)
        draws += int(reward == 0)
        losses += int(reward < 0)
    return {
        "win_rate": wins / episodes,
        "draw_rate": draws / episodes,
        "loss_rate": losses / episodes,
        "mean_reward": total_reward / episodes,
    }


def plot_learning_curve(windows, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    episodes = [row["episode"] for row in windows]
    ax.plot(
        episodes,
        [row["mean_reward"] for row in windows],
        marker="o",
        color="#3b6ea5",
    )
    ax.axhline(0.0, color="#c8553d", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean reward per window")
    ax.set_title("Monte Carlo control learning curve")
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_stick_values(agent, path):
    player_sums = list(range(12, 22))
    dealer_cards = list(range(1, 11))
    values = np.zeros((len(player_sums), len(dealer_cards)))
    for row, player_sum in enumerate(player_sums):
        for col, dealer_card in enumerate(dealer_cards):
            state = (player_sum, dealer_card, 0)
            values[row, col] = agent.q_values(state)[0]

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    image = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(dealer_cards)))
    ax.set_xticklabels(dealer_cards)
    ax.set_yticks(range(len(player_sums)))
    ax.set_yticklabels(player_sums)
    ax.set_xlabel("Dealer showing")
    ax.set_ylabel("Player sum (no usable ace)")
    ax.set_title("Learned value of sticking")
    fig.colorbar(image, ax=ax, label="Q(stick)")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    env = make_env()
    agent = MonteCarloAgent(epsilon=args.epsilon, seed=args.seed)

    rewards = []
    for _ in range(args.episodes):
        state, _ = env.reset()
        trajectory = []
        done = False
        reward = 0.0
        while not done:
            action = agent.select_action(state)
            trajectory.append((state, action))
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        agent.update_episode(trajectory, reward)
        rewards.append(reward)

    windows = []
    for start in range(0, len(rewards), WINDOW):
        chunk = rewards[start : start + WINDOW]
        if chunk:
            windows.append(
                {
                    "episode": start + len(chunk),
                    "mean_reward": float(np.mean(chunk)),
                }
            )

    evaluation = evaluate_policy(agent, env, args.eval_episodes)

    bundle = {
        "q_table": agent.q_table,
        "epsilon": args.epsilon,
        "episodes": args.episodes,
    }
    bundle_path = model_dir / "q_table.joblib"
    joblib.dump(bundle, bundle_path)

    metrics = {
        "training": {
            "episodes": args.episodes,
            "epsilon": args.epsilon,
            "states_learned": int(len(agent.q_table)),
            "windows": windows,
        },
        "evaluation": {"episodes": args.eval_episodes, **evaluation},
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_learning_curve(windows, figure_dir / "learning_curve.png")
    plot_stick_values(agent, figure_dir / "stick_values.png")

    print(f"Episodes: {args.episodes:,} | states learned: {len(agent.q_table):,}")
    print(
        f"Evaluation ({args.eval_episodes:,} games): "
        f"win {evaluation['win_rate']:.1%} | draw {evaluation['draw_rate']:.1%} | "
        f"loss {evaluation['loss_rate']:.1%} | mean reward {evaluation['mean_reward']:.3f}"
    )
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
