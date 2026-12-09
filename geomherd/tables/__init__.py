
"""LaTeX table builders.

Implementation lives in `latex.py`; this re-exports it so
existing imports keep working.
"""

from .latex import *  # noqa: F401,F403
from .latex import __all__  # noqa: F401

__all__ = [
    "lead_time_table",
    "paired_table",
]


