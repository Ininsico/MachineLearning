from src.agent import MonteCarloAgent
from src.env import make_env
from src.train import evaluate_policy


def test_environment_observation_shape():
    env = make_env()
    state, _ = env.reset(seed=0)
    assert len(state) == 3
    assert 4 <= state[0] <= 21
    assert 1 <= state[1] <= 10
    assert state[2] in (0, 1)


def test_agent_actions_are_legal():
    agent = MonteCarloAgent(seed=0)
    for _ in range(50):
        assert agent.select_action((15, 7, 0)) in (0, 1)


def test_running_mean_update():
    agent = MonteCarloAgent()
    state = (15, 7, 0)
    agent.update_episode([(state, 1)], reward=1.0)
    assert agent.q_values(state)[1] == 1.0
    agent.update_episode([(state, 1)], reward=-1.0)
    assert agent.q_values(state)[1] == 0.0


def test_evaluation_rates_sum_to_one():
    agent = MonteCarloAgent(seed=0)
    metrics = evaluate_policy(agent, make_env(), episodes=40)
    assert abs(
        metrics["win_rate"] + metrics["draw_rate"] + metrics["loss_rate"] - 1.0
    ) < 1e-9
    assert -1.0 <= metrics["mean_reward"] <= 1.0


def test_short_training_loop_runs():
    env = make_env()
    agent = MonteCarloAgent(seed=0)
    for _ in range(25):
        state, _ = env.reset()
        trajectory = [(state, agent.select_action(state))]
        state, reward, terminated, truncated, _ = env.step(trajectory[0][1])
        agent.update_episode(trajectory, reward)
    assert len(agent.q_table) >= 1
