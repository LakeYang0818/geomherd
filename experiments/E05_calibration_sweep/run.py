
#!/usr/bin/env python3
"""5x5 sweep over (k_sigma, h_sigma) giving the precision/recall frontier and ARL0.

Claim served: C6 C10
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent, doc=__doc__))


