"""
Patch `common/abm/llm_tau_star.py` to expose the order-parameter k_sigma
event detector as the production τ* labeler.

Sprint 2 Priority B. The repo's existing `llm_tau_star.py` exposes
`heuristic_tau_star()` with a `HeuristicConfig` that uses an absolute
|M(t)| > threshold criterion. That criterion is sensitive to the persona
mix because the steady-state |M(t)| varies by persona — it works on CWS-
matched mixes but fires too eagerly on momentum-heavy or contrarian-heavy
mixes.

The order-parameter k_sigma detector (in `llm_event_definition.py`) uses a
*relative* baseline-σ threshold, which is invariant to the persona-mix
shift. This patch wires it in as a new public entrypoint
`production_tau_star()` while keeping the legacy `heuristic_tau_star()`
intact for backward compatibility.

This is not a textual file edit — it's a runtime registration. Importing
this module installs the production τ* function as
`common.abm.llm_tau_star.production_tau_star` and as the default for
`combined_tau_star(production=True)`. To make the patch permanent, copy
the body of `_install()` into `common/abm/llm_tau_star.py` directly.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from llm_event_definition import (  # noqa: E402
    EventDefinitionConfig,
    detect_event_t,
    production_event_t,
)


def _install() -> None:
    """Install the production τ* on common.abm.llm_tau_star at import time."""
    import common.abm.llm_tau_star as legacy

    def production_tau_star(
        action_history: np.ndarray,
        skip_initial: int = 100,
        baseline_window: int = 200,
        k_sigma: float = 2.5,
        order_parameter_persist_steps: int = 3,
    ) -> int:
        """Production τ* labeler for the LLM-agent substrate.

        Replaces the v33b action-majority detector that pinned every
        event_t to skip_initial. See `llm_event_definition.py` for the
        underlying definition + smoke test.
        """
        cfg = EventDefinitionConfig(
            definition="order_parameter",
            skip_initial=int(skip_initial),
            baseline_window=int(baseline_window),
            k_sigma=float(k_sigma),
            order_parameter_persist_steps=int(order_parameter_persist_steps),
        )
        return detect_event_t(action_history, cfg)

    legacy.production_tau_star = production_tau_star

    # Also wrap combined_tau_star with a `production=True` shortcut so that
    # E1 callers can opt in without rewriting their config plumbing.
    if not hasattr(legacy, "_combined_tau_star_original"):
        legacy._combined_tau_star_original = legacy.combined_tau_star

    def combined_tau_star_v2(
        action_history: np.ndarray,
        population_seed: int,
        abm_seed: int,
        behavioral_uniformity: float,
        cfg: Optional["legacy.CombinedTauStarConfig"] = None,
        golden_samples=None,
        production: bool = True,
    ) -> Dict:
        if not production:
            return legacy._combined_tau_star_original(
                action_history,
                population_seed=population_seed,
                abm_seed=abm_seed,
                behavioral_uniformity=behavioral_uniformity,
                cfg=cfg,
                golden_samples=golden_samples,
            )
        # Production path — rely on the order-parameter detector.
        skip_initial = (cfg.heuristic_cfg.skip_initial
                        if cfg is not None and cfg.heuristic_cfg is not None
                        else 100)
        tau_h = production_tau_star(
            action_history, skip_initial=skip_initial,
        )
        # Honor any matching golden sample if available.
        if (cfg is not None and golden_samples is not None and cfg.golden_priority):
            for g in golden_samples:
                if (
                    g.population_seed == population_seed
                    and g.abm_seed == abm_seed
                    and abs(g.behavioral_uniformity - behavioral_uniformity) < 1e-4
                ):
                    return {
                        "tau_star": int(g.tau_star),
                        "source": "golden",
                        "tau_heuristic": int(tau_h),
                        "tau_golden": int(g.tau_star),
                        "disagrees": (
                            tau_h >= 0 and abs(tau_h - g.tau_star) > cfg.disagreement_window
                        ),
                    }
        return {
            "tau_star": int(tau_h),
            "source": "heuristic_production",
            "tau_heuristic": int(tau_h),
            "tau_golden": -1,
            "disagrees": False,
        }

    legacy.combined_tau_star = combined_tau_star_v2


_install()


def main() -> None:
    """Verify the patch installed and self-tests pass."""
    import common.abm.llm_tau_star as legacy
    assert hasattr(legacy, "production_tau_star"), "production_tau_star not installed"
    print("[patch_llm_tau_star] production_tau_star installed.")

    # Round-trip on a synthetic stream
    rng = np.random.default_rng(0)
    T, N = 800, 100
    flip_t = 400
    a = rng.choice([-1, 0, 1], size=(T, N), p=[0.4, 0.2, 0.4])
    common = rng.choice([-1, 1], size=T - flip_t)
    a[flip_t:] = np.where(
        rng.random((T - flip_t, N)) < 0.85,
        np.broadcast_to(common[:, None], (T - flip_t, N)),
        a[flip_t:],
    )
    tau_p = legacy.production_tau_star(a)
    print(f"[patch_llm_tau_star] synthetic τ* = {tau_p}  (expected near {flip_t})")
    assert flip_t - 50 < tau_p < flip_t + 100, "production τ* did not fire near flip"
    print("[patch_llm_tau_star] OK")


if __name__ == "__main__":
    main()
