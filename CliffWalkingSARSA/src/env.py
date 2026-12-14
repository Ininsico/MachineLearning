"""Gymnasium CliffWalking environment helpers."""

import gymnasium as gym

from .config import MAX_STEPS


def make_env(max_episode_steps=MAX_STEPS):
    env = gym.make("CliffWalking-v1")
    return gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)


def decode_state(state, width=12):
    return divmod(int(state), width)
