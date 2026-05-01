"""CLI wrapper for the root RLHF entrypoint."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_rlhf import main


if __name__ == "__main__":
    main()
