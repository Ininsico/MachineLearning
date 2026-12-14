"""Gymnasium Blackjack environment helper."""

import gymnasium as gym


def make_env():
    return gym.make("Blackjack-v1", sab=True, natural=False)
