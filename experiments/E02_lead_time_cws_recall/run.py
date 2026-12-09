
#!/usr/bin/env python3
"""Lead time on CWS at the recall-oriented operating point (0.5, 2.0). This is the power fix for the paired comparison.

Claim served: C1 C5
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent, doc=__doc__))


