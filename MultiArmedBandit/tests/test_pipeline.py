import numpy as np

from src.agents import EpsilonGreedy, ThompsonSampling, UCB1
from src.env import ARM_PROBABILITIES, BernoulliBandit
from src.train import run_experiment


def test_bandit_probabilities_and_optimal_arm():
    bandit = BernoulliBandit()
    assert bandit.n_arms == len(ARM_PROBABILITIES)
    assert bandit.optimal_arm == int(np.argmax(ARM_PROBABILITIES))
    rewards = [bandit.pull(bandit.optimal_arm) for _ in range(2000)]
    assert 0.6 < np.mean(rewards) < 0.8


def test_epsilon_greedy_updates_values():
    agent = EpsilonGreedy(n_arms=5, seed=0)
    agent.update(2, 1)
    agent.update(2, 0)
    assert agent.counts[2] == 2
    assert agent.values[2] == 0.5
    assert 0 <= agent.select() < 5


def test_ucb_tries_every_arm_first():
    agent = UCB1(n_arms=4, seed=0)
    seen = set()
    for _ in range(4):
        arm = agent.select()
        seen.add(arm)
        agent.update(arm, 0)
    assert seen == {0, 1, 2, 3}


def test_thompson_posterior_updates():
    agent = ThompsonSampling(n_arms=3, seed=0)
    agent.update(1, 1)
    agent.update(1, 0)
    assert agent.alpha[1] == 2.0
    assert agent.beta[1] == 2.0
    assert 0 <= agent.select() < 3


def test_experiment_smoke():
    summary, curves = run_experiment(ARM_PROBABILITIES, steps=25, runs=2, seed=0)
    assert set(summary) == {"epsilon_greedy", "ucb1", "thompson"}
    for data in curves.values():
        assert len(data["reward"]) == 25
        assert len(data["regret"]) == 25
