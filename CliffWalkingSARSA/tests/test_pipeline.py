from src.agents import TabularAgent
from src.env import decode_state, make_env
from src.train import train_agent


def test_environment_reset_and_step():
    env = make_env()
    state, _ = env.reset(seed=0)
    assert state == 36
    next_state, reward, terminated, truncated, _ = env.step(0)
    assert reward == -1.0
    assert not terminated and not truncated


def test_cliff_penalty():
    env = make_env()
    env.reset(seed=0)
    _, reward, terminated, truncated, _ = env.step(1)
    assert reward == -100.0
    assert not terminated and not truncated


def test_decode_state():
    assert decode_state(36) == (3, 0)
    assert decode_state(47) == (3, 11)


def test_q_learning_update():
    agent = TabularAgent(n_states=48, n_actions=4)
    agent.update_q_learning(36, 0, 1.0, 24, terminal=True)
    assert agent.q_table[36, 0] > 0.0


def test_sarsa_update_uses_next_action():
    agent = TabularAgent(n_states=48, n_actions=4, learning_rate=1.0, gamma=0.5)
    agent.q_table[24, 1] = 2.0
    agent.update_sarsa(36, 0, 0.0, 24, 1, terminal=False)
    assert agent.q_table[36, 0] == 1.0


def test_actions_stay_in_range():
    agent = TabularAgent(seed=0)
    for _ in range(50):
        assert 0 <= agent.act(0) < 4


def test_tiny_training_loop_runs():
    env = make_env()
    agent = TabularAgent(seed=0)
    returns = train_agent(agent, env, episodes=3, method="sarsa")
    assert len(returns) == 3
