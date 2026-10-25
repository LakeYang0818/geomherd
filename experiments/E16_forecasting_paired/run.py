
#!/usr/bin/env python3
"""Paired significance test for the forecasting head. RESCOPED.

Claim served: C11 (rescoped)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent, doc=__doc__))


