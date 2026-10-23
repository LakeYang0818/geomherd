
#!/usr/bin/env python3
"""Tail index, volatility ACF slope and excess kurtosis of the substrate.

Claim served: setup credibility
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent, doc=__doc__))


