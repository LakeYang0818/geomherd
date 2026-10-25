
"""Release checks.

Implementation lives in `checks.py`; this re-exports it so
existing imports keep working.
"""

from .checks import *  # noqa: F401,F403
from .checks import __all__  # noqa: F401

__all__ = [
    "BANNED_LITERALS",
    "anonymisation_scan",
    "macros_have_provenance",
    "no_placeholders",
]


