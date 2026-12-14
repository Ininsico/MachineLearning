"""Project paths and defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SEED = 42
VARIANCE_TARGET = 0.95
