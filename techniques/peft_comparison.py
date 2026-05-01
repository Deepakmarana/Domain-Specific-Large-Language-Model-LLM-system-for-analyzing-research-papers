"""Compatibility module exposing the local PEFT comparison implementation."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from peft_comparison_impl import *  # noqa: F401,F403
