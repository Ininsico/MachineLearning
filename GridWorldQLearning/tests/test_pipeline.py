from src.agent import QLearningAgent
from src.env import GridWorld


def test_reset_and_encoding():
    env = GridWorld(size=4, obstacles=[])
    state = env.reset()
    assert state == 0
    assert env.decode(0) == (0, 0)
    assert env.encode((3, 3)) == 15


def test_blocked_move_keeps_position():
    env = GridWorld(size=3, obstacles=[(0, 1)])
    env.reset()
    env.step(1)
    assert env.position == (0, 0)


def test_goal_awards_reward_and_terminates():
    env = GridWorld(size=2, obstacles=[])
    env.reset()
    env.step(1)
    state, reward, done = env.step(2)
    assert state == 3
    assert reward == 1.0
    assert done is True


def test_q_update_moves_toward_terminal_reward():
    agent = QLearningAgent(n_states=4, n_actions=4, learning_rate=0.5)
    agent.update(state=0, action=1, reward=1.0, next_state=1, terminal=True)
    assert agent.q_table[0, 1] > 0.0


def test_greedy_action_follows_q_table():
    agent = QLearningAgent(n_states=3, n_actions=4)
    agent.q_table[1] = [0.1, 2.0, 0.3, 0.0]
    assert agent.greedy_action(1) == 1
    assert agent.act(1, epsilon=0.0) == 1


def test_short_training_improves_policy():
    env = GridWorld(size=3, obstacles=[])
    agent = QLearningAgent(env.n_states, env.n_actions, learning_rate=0.2, seed=0)
    for _ in range(400):
        state = env.reset()
        done = False
        while not done:
            action = agent.act(state, epsilon=0.2)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
    state = env.reset()
    done = False
    while not done:
        state, _, done = env.step(agent.greedy_action(state))
    assert env.position == env.goal
