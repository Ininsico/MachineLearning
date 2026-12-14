"""Pytest configuration: make the project root importable as a package path."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
# pytest imports conftest.py before collecting the test modules, so putting the
# project root on sys.path here is what allows the tests to use `from src...`.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
