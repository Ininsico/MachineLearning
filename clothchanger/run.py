#!/usr/bin/env python
"""ClothChanger entry point.

    python run.py            # live web UI on camera 0
    python run.py --help     # all commands
"""

import sys
from pathlib import Path

# Put the repository root first on sys.path so `python run.py` works from any
# working directory and always imports the local package, not an installed one.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from clothchanger.cli import main  # noqa: E402

if __name__ == "__main__":
    # main() returns the process exit code (0 ok, 1+ error, 130 on Ctrl-C).
    sys.exit(main())
