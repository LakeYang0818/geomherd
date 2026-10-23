
#!/usr/bin/env python3
"""AA-MI comparator sweep: is its weakness genuine or a configuration artefact?

Claim served: fairness of C5
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent, doc=__doc__))


