"""Project paths and defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SEED = 42
EPISODES = 500
LEARNING_RATE = 0.5
GAMMA = 1.0
EPSILON = 0.1
MAX_STEPS = 200
EVAL_EPISODES = 100
N_STATES = 48
N_ACTIONS = 4
