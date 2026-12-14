"""Project paths and defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SEED = 42
EPISODES = 100000
EVAL_EPISODES = 20000
EPSILON = 0.1
WINDOW = 5000
