
#!/usr/bin/env python3
"""Sensitivity of the sign decomposition to (kappa_plus, kappa_minus).

Claim served: robustness
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent, doc=__doc__))


