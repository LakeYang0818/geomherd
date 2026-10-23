
"""Sign-lock: the single most important guard before touching real data.

If the similarity/distance convention is inverted anywhere in the chain
(features -> sim -> d = 1 - sim -> edges -> Ollivier-Ricci), every real
result comes out backwards and still *looks* plausible. This test makes
that failure loud and immediate.

Run standalone:   python tests/test_sign_lock.py
Run under pytest: pytest tests/test_sign_lock.py -v
"""

from __future__ import annotations

import sys
import numpy as np


def synth_actions(T=240, N=80, mode="herd", seed=0, n_codes=6, density=0.35):
    """Generate an action matrix that provably tightens (or disperses) over time.

    Returns (T, N) int with 0 = no action, 1..n_codes = action codes,
    matching the realdata substrate encoding.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, 1))                 # common factor
    ramp = np.linspace(0.0, 1.0, T)[:, None]        # coordination strength over time
    if mode == "disperse":
        ramp = ramp[::-1]
    idio = rng.standard_normal((T, N))
    latent = ramp * z + (1.0 - ramp) * idio         # agents align, or scatter

    # map latent -> small integer codes
    lo, hi = np.quantile(latent, 0.02), np.quantile(latent, 0.98)
    scaled = np.clip((latent - lo) / max(hi - lo, 1e-9), 0, 1)
    codes = 1 + np.floor(scaled * (n_codes - 1e-9)).astype(int)

    # sparsify to mimic real wallet activity
    mask = rng.random((T, N)) < density
    A = np.where(mask, codes, 0).astype(int)
    return A


def _curvature_series(A):
    """Call the repo's real geometry pass.

    >>> INTEGRATE: point this at the actual entry point. The dump exposed a
    curvature-from-actions path used by run_trajectory; wire it here.
    """
    try:
        from geomherd.geometry import curvature_from_actions  # type: ignore
        return np.asarray(curvature_from_actions(A, edge_semantic="coactive_agreement"))
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Could not import the repo geometry entry point. Edit "
            "_curvature_series() in tests/test_sign_lock.py to call your real "
            f"curvature function. Underlying error: {exc}"
        ) from exc


def _trend(x):
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    t = np.arange(len(x))[ok]
    return float(np.polyfit(t, x[ok], 1)[0]) if ok.sum() > 5 else float("nan")


def test_sign_lock():
    herd = _trend(_curvature_series(synth_actions(mode="herd", seed=0)))
    disp = _trend(_curvature_series(synth_actions(mode="disperse", seed=0)))

    print(f"  tightening-herd curvature trend : {herd:+.6e}  (must be > 0)")
    print(f"  dispersing-herd curvature trend : {disp:+.6e}  (must be < 0)")

    assert herd > 0, (
        "SIGN INVERTED: a tightening herd produced FALLING curvature. "
        "Check d = 1 - sim and the edge-weight convention before running real data."
    )
    assert disp < 0, (
        "SIGN INVERTED: a dispersing herd produced RISING curvature."
    )
    assert herd > disp, "Herd and disperse trends are not separated."


def test_sign_lock_multi_seed():
    """Same claim across seeds, so a single lucky draw can't pass the gate."""
    herds, disps = [], []
    for s in range(5):
        herds.append(_trend(_curvature_series(synth_actions(mode="herd", seed=s))))
        disps.append(_trend(_curvature_series(synth_actions(mode="disperse", seed=s))))
    print(f"  herd trends    : {[f'{h:+.2e}' for h in herds]}")
    print(f"  disperse trends: {[f'{d:+.2e}' for d in disps]}")
    assert all(h > 0 for h in herds), "At least one seed inverted the herd sign."
    assert all(d < 0 for d in disps), "At least one seed inverted the disperse sign."


if __name__ == "__main__":
    failures = 0
    for fn in (test_sign_lock, test_sign_lock_multi_seed):
        print(f"\n[{fn.__name__}]")
        try:
            fn()
            print("  PASS")
        except AssertionError as e:
            failures += 1
            print(f"  FAIL: {e}")
        except RuntimeError as e:
            failures += 1
            print(f"  ERROR: {e}")
    print(f"\n{'ALL SIGN-LOCK CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'}")
    sys.exit(1 if failures else 0)



