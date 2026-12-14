"""Project paths and defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SEED = 42
GRID_SIZE = 6
OBSTACLES = [(1, 1), (2, 3), (3, 1), (4, 4)]
MAX_STEPS = 100
