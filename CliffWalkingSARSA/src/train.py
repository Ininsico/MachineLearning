"""Compare SARSA and Q-learning on the CliffWalking environment.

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

from .agents import TabularAgent
from .config import (
    DEFAULT_SEED,
    EPSILON,
    EPISODES,
    EVAL_EPISODES,
    GAMMA,
    LEARNING_RATE,
    N_ACTIONS,
    N_STATES,
    RESULTS_DIR,
)
from .env import decode_state, make_env

PLOT_DPI = 150


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare SARSA and Q-learning.")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


def train_agent(agent, env, episodes, method):
    returns = []
    for _ in range(episodes):
        state, _ = env.reset()
        action = agent.act(state)
        total = 0.0
        done = False
        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_action = agent.act(next_state) if not done else None
            if method == "q_learning":
                agent.update_q_learning(state, action, reward, next_state, done)
            else:
                agent.update_sarsa(
                    state, action, reward, next_state, next_action, done
                )
            state = next_state
            action = next_action
            total += reward
        returns.append(total)
    return returns


def evaluate_policy(agent, env, episodes):
    returns = []
    steps = []
    successes = 0
    for _ in range(episodes):
        state, _ = env.reset()
        total = 0.0
        length = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.greedy_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            length += 1
        returns.append(total)
        steps.append(length)
        successes += int(terminated)
    return {
        "success_rate": float(successes / episodes),
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(steps)),
    }


def greedy_path(agent, env, limit=100):
    state, _ = env.reset()
    path = [decode_state(state)]
    terminated = False
    truncated = False
    while not (terminated or truncated) and len(path) < limit:
        action = agent.greedy_action(state)
        state, _, terminated, truncated, _ = env.step(action)
        path.append(decode_state(state))
    return [[int(row), int(col)] for row, col in path]


def plot_learning_curves(curves, path, window=20):
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for name, returns in curves.items():
        smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
        ax.plot(smoothed, label=f"{name} ({window}-episode average)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title("CliffWalking learning curves")
    ax.legend()
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_paths(paths, path, width=12, height=4):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    for ax, (name, route) in zip(axes, paths.items()):
        ax.add_patch(
            plt.Rectangle((0, 0), width, height, color="#f4f4f4", edgecolor="none")
        )
        for col in range(1, width - 1):
            ax.add_patch(plt.Rectangle((col, 0), 1, 1, color="#d97b7b"))
        rows = [height - 1 - row for row, _ in route]
        cols = [col for _, col in route]
        ax.plot(
            [col + 0.5 for col in cols],
            [row + 0.5 for row in rows],
            marker="o",
            markersize=4,
            linewidth=1.8,
            color="#2f5597",
        )
        ax.text(0.5, 0.5, "S", ha="center", va="center", fontsize=11)
        ax.text(width - 0.5, 0.5, "G", ha="center", va="center", fontsize=11)
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name)
        ax.set_aspect("equal")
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
    agents = {
        "q_learning": TabularAgent(
            N_STATES,
            N_ACTIONS,
            learning_rate=LEARNING_RATE,
            gamma=GAMMA,
            epsilon=EPSILON,
            seed=args.seed,
        ),
        "sarsa": TabularAgent(
            N_STATES,
            N_ACTIONS,
            learning_rate=LEARNING_RATE,
            gamma=GAMMA,
            epsilon=EPSILON,
            seed=args.seed,
        ),
    }

    curves = {}
    evaluation = {}
    paths = {}
    for name, agent in agents.items():
        method = "q_learning" if name == "q_learning" else "sarsa"
        curves[name] = train_agent(agent, env, args.episodes, method)
        evaluation[name] = evaluate_policy(agent, env, args.eval_episodes)
        paths[name] = greedy_path(agent, env)

    bundle = {
        "q_learning": agents["q_learning"].q_table,
        "sarsa": agents["sarsa"].q_table,
        "states": N_STATES,
        "actions": N_ACTIONS,
    }
    bundle_path = model_dir / "q_tables.joblib"
    joblib.dump(bundle, bundle_path)

    metrics = {
        "environment": {"name": "CliffWalking-v1", "states": N_STATES, "actions": N_ACTIONS},
        "training": {
            "episodes": args.episodes,
            "learning_rate": LEARNING_RATE,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "last_50_mean_return": {
                name: float(np.mean(values[-50:]))
                for name, values in curves.items()
            },
        },
        "evaluation": evaluation,
        "greedy_paths": paths,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_learning_curves(curves, figure_dir / "learning_curves.png")
    plot_paths(paths, figure_dir / "greedy_paths.png")

    print(f"Episodes per agent: {args.episodes:,}")
    for name in agents:
        print(
            f"{name:11s} | last-50 return {metrics['training']['last_50_mean_return'][name]:8.2f} | "
            f"eval return {evaluation[name]['mean_return']:7.2f} | "
            f"success {evaluation[name]['success_rate']:.1%} | "
            f"steps {evaluation[name]['mean_steps']:.1f}"
        )
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
