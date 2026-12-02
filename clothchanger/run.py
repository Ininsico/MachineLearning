#!/usr/bin/env python
"""ClothChanger entry point.

    python run.py            # live web UI on camera 0
    python run.py --help     # all commands
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clothchanger.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
