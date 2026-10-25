
"""Sign-lock runner that works BEFORE repo geometry is wired.

Uses the repo curvature pass if importable, otherwise the E17 proxy, so you
can lock the sign convention today and re-run after integration.

    python tools/run_sign_lock.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_sign_lock import synth_actions, _trend  # noqa: E402
from experiments.E17_realdata_retrospective.run import (  # noqa: E402
    curvature_series, _repo_geometry_available,
)


def main() -> int:
    backend = "repo" if _repo_geometry_available() else "PROXY_PLUMBING_ONLY"
    print(f"geometry backend: {backend}\n")

    cfg = {"edge_semantic": "coactive_agreement", "geometry_window": 24}
    herds, disps = [], []
    for s in range(5):
        herds.append(_trend(curvature_series(synth_actions(mode="herd", seed=s), cfg)))
        disps.append(_trend(curvature_series(synth_actions(mode="disperse", seed=s), cfg)))

    print("seed  herd_trend     disperse_trend   ok")
    fails = 0
    for s, (h, d) in enumerate(zip(herds, disps)):
        ok = (h > 0) and (d < 0)
        fails += (not ok)
        print(f"{s:>4}  {h:+.4e}   {d:+.4e}    {'PASS' if ok else 'FAIL'}")

    print()
    if fails:
        print(f"SIGN-LOCK FAILED on {fails}/5 seeds.")
        print("A tightening herd MUST raise curvature. Check d = 1 - sim and the")
        print("edge-weight convention before running any real data.")
        return 1
    print("SIGN-LOCK PASSED on 5/5 seeds.")
    if backend.startswith("PROXY"):
        print("NOTE: proxy backend. Re-run after wiring repo geometry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())



