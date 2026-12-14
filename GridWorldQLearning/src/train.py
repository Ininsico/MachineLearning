"""Train a tabular Q-learning agent on the grid world.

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

from .agent import QLearningAgent
from .config import DEFAULT_SEED, RESULTS_DIR
from .env import ACTION_NAMES, ACTIONS, GridWorld

PLOT_DPI = 150


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train grid-world Q-learning.")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


def evaluate_policy(agent, env, episodes):
    returns = []
    steps = []
    successes = 0
    for _ in range(episodes):
        state = env.reset()
        done = False
        episode_return = 0.0
        length = 0
        while not done:
            state, reward, done = env.step(agent.greedy_action(state))
            episode_return += reward
            length += 1
        returns.append(episode_return)
        steps.append(length)
        successes += int(env.position == env.goal)
    return {
        "success_rate": float(successes / episodes),
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(steps)),
    }


def plot_learning_curve(returns, path, window=25):
    smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(returns, alpha=0.25, color="#3b6ea5", label="episode return")
    ax.plot(
        range(window - 1, len(returns)),
        smoothed,
        color="#c8553d",
        linewidth=2,
        label=f"{window}-episode moving average",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title("Q-learning progress")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_policy(agent, env, path):
    arrows = ["^", ">", "v", "<"]
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    for row in range(env.size):
        for col in range(env.size):
            y = env.size - 1 - row
            if (row, col) in env.obstacles:
                ax.add_patch(plt.Rectangle((col, y), 1, 1, color="#555555"))
            elif (row, col) == env.goal:
                ax.add_patch(plt.Rectangle((col, y), 1, 1, color="#d9ead3"))
                ax.text(col + 0.5, y + 0.5, "G", ha="center", va="center", fontsize=14)
            elif (row, col) == env.start:
                ax.add_patch(plt.Rectangle((col, y), 1, 1, color="#cfe2f3"))
                ax.text(col + 0.5, y + 0.5, "S", ha="center", va="center", fontsize=14)
            else:
                action = int(np.argmax(agent.q_table[env.encode((row, col))]))
                ax.text(
                    col + 0.5,
                    y + 0.5,
                    arrows[action],
                    ha="center",
                    va="center",
                    fontsize=13,
                )
    ax.set_xlim(0, env.size)
    ax.set_ylim(0, env.size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Greedy policy after training")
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

    env = GridWorld()
    agent = QLearningAgent(
        env.n_states, env.n_actions, seed=args.seed
    )

    returns = []
    steps = []
    for episode in range(args.episodes):
        epsilon = max(0.05, 0.9 * (1.0 - episode / args.episodes))
        state = env.reset()
        done = False
        episode_return = 0.0
        length = 0
        while not done:
            action = agent.act(state, epsilon=epsilon)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            episode_return += reward
            length += 1
        returns.append(episode_return)
        steps.append(length)

    evaluation = evaluate_policy(agent, env, args.eval_episodes)

    bundle = {
        "q_table": agent.q_table,
        "grid_size": env.size,
        "obstacles": sorted(env.obstacles),
        "actions": ACTION_NAMES,
    }
    bundle_path = model_dir / "q_table.joblib"
    joblib.dump(bundle, bundle_path)

    metrics = {
        "environment": {
            "grid_size": env.size,
            "obstacles": sorted(env.obstacles),
            "start": list(env.start),
            "goal": list(env.goal),
            "max_steps": env.max_steps,
        },
        "training": {
            "episodes": args.episodes,
            "mean_return_last_50": float(np.mean(returns[-50:])),
            "mean_steps_last_50": float(np.mean(steps[-50:])),
        },
        "evaluation": evaluation,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_learning_curve(returns, figure_dir / "learning_curve.png")
    plot_policy(agent, env, figure_dir / "learned_policy.png")

    print(f"Episodes: {args.episodes:,}")
    print(
        f"Training (last 50): return {np.mean(returns[-50:]):.3f} | steps {np.mean(steps[-50:]):.1f}"
    )
    print(
        "Evaluation: "
        f"success {evaluation['success_rate']:.1%} | "
        f"return {evaluation['mean_return']:.3f} | "
        f"steps {evaluation['mean_steps']:.1f}"
    )
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
