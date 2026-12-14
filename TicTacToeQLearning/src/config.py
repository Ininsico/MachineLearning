"""Project paths and defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SEED = 42
EPISODES = 20000
LEARNING_RATE = 0.2
GAMMA = 0.9
EVAL_EPISODES = 1000
WINDOW = 1000
