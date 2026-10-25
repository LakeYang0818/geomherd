
#!/usr/bin/env python3
"""Lead time on CWS at the precision-oriented operating point (2.0, 4.0).

Claim served: C2 C5 C6
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent, doc=__doc__))


