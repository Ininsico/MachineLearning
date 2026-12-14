"""Compare epsilon-greedy, UCB1, and Thompson sampling on a Bernoulli bandit.

Run from the project directory:

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .agents import EpsilonGreedy, ThompsonSampling, UCB1
from .config import DEFAULT_SEED, N_ARMS, RESULTS_DIR, RUNS, STEPS
from .env import ARM_PROBABILITIES, BernoulliBandit

PLOT_DPI = 150


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare bandit algorithms.")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


def agent_factories():
    return {
        "epsilon_greedy": lambda seed: EpsilonGreedy(N_ARMS, epsilon=0.1, seed=seed),
        "ucb1": lambda seed: UCB1(N_ARMS, exploration=2.0, seed=seed),
        "thompson": lambda seed: ThompsonSampling(N_ARMS, seed=seed),
    }


def run_single(agent, probabilities, steps, seed):
    bandit = BernoulliBandit(probabilities, seed=seed)
    cumulative_reward = 0.0
    cumulative_regret = 0.0
    optimal_actions = 0
    reward_curve = []
    regret_curve = []
    for _ in range(steps):
        arm = agent.select()
        reward = bandit.pull(arm)
        agent.update(arm, reward)
        cumulative_reward += reward
        cumulative_regret += bandit.optimal_value - bandit.probabilities[arm]
        optimal_actions += int(arm == bandit.optimal_arm)
        reward_curve.append(cumulative_reward)
        regret_curve.append(cumulative_regret)
    return (
        np.asarray(reward_curve),
        np.asarray(regret_curve),
        optimal_actions / steps,
    )


def run_experiment(probabilities, steps, runs, seed):
    summary = {}
    curves = {}
    for name, factory in agent_factories().items():
        reward_curves = []
        regret_curves = []
        optimal_rates = []
        for run in range(runs):
            agent = factory(seed + run)
            rewards, regrets, optimal_rate = run_single(
                agent, probabilities, steps, seed + 1000 + run
            )
            reward_curves.append(rewards)
            regret_curves.append(regrets)
            optimal_rates.append(optimal_rate)
        curves[name] = {
            "reward": np.mean(reward_curves, axis=0),
            "regret": np.mean(regret_curves, axis=0),
        }
        summary[name] = {
            "mean_total_reward": float(np.mean([curve[-1] for curve in reward_curves])),
            "mean_total_regret": float(np.mean([curve[-1] for curve in regret_curves])),
            "optimal_action_rate": float(np.mean(optimal_rates)),
        }
    return summary, curves


def plot_curves(curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, data in curves.items():
        axes[0].plot(data["reward"], label=name, linewidth=1.8)
        axes[1].plot(data["regret"], label=name, linewidth=1.8)
    axes[0].set_title("Average cumulative reward")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Reward")
    axes[1].set_title("Average cumulative regret")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Regret")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    summary, curves = run_experiment(
        ARM_PROBABILITIES, args.steps, args.runs, args.seed
    )

    metrics = {
        "environment": {
            "n_arms": N_ARMS,
            "probabilities": ARM_PROBABILITIES.tolist(),
            "optimal_arm": int(np.argmax(ARM_PROBABILITIES)),
            "optimal_value": float(np.max(ARM_PROBABILITIES)),
        },
        "experiment": {"steps": args.steps, "runs": args.runs, "seed": args.seed},
        "agents": summary,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_curves(curves, figure_dir / "bandit_curves.png")

    print(f"Steps: {args.steps:,} | runs: {args.runs} | arms: {N_ARMS}")
    print(
        "Optimal arm: "
        f"{np.argmax(ARM_PROBABILITIES)} (p={np.max(ARM_PROBABILITIES):.2f})"
    )
    print("\nAgent comparison:")
    for name, values in summary.items():
        print(
            f"  {name:14s} reward {values['mean_total_reward']:7.1f} | "
            f"regret {values['mean_total_regret']:7.1f} | "
            f"optimal {values['optimal_action_rate']:.1%}"
        )
    print("\nArtifacts:")
    for artifact in (metrics_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
