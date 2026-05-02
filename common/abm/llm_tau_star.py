"""
common/abm/llm_tau_star.py — Cascade-onset ground-truth annotation for
the LLM-agent substrate (Paper 1 §2.1 + §6.2 limitations).

Calibrated ABMs have an analytic phase boundary (CWS: |M(t)| = 1 -
tanh(κ·M); CTZ: max_group_size cap), so τ* is a definitional output of
the simulator. LLM-agent simulators have no analytic phase boundary —
we have to define τ* via a combination of:

  1. **Heuristic order-parameter threshold**: same shape as the ABM
     definition, applied to the LLM-agent action stream. The heuristic
     is calibrated against the ABM's analytic τ* on synthetic
     trajectories. Reusable, automatic.

  2. **Golden hand-labeled samples**: a small set of LLM-agent
     trajectories with τ* annotated by humans inspecting the action
     stream and price trajectory. Used to (a) validate the heuristic
     and (b) provide an additional ground-truth source the heuristic
     never sees during calibration.

The two are concatenated for the final τ* set: heuristic-labeled
trajectories + golden-labeled trajectories. We report results both ways
in the paper (and in §6.2 acknowledge the heuristic dependency).

This module exposes:
  * `heuristic_tau_star`  — the automatic labeler
  * `calibrate_heuristic_threshold` — fit threshold on ABM trajectories
  * `load_golden_samples`  — read hand-labeled JSON
  * `combined_tau_star`    — final τ* used by §4.1 evaluation
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# Heuristic order-parameter labeler
# =============================================================================


@dataclass
class HeuristicConfig:
    """Order-parameter heuristic for τ*.

    The heuristic computes |M(t)| := |mean of agent actions at time t|
    in a rolling window, then declares cascade onset at the first t at
    which |M(t)| exceeds threshold for `min_persist_steps` consecutive
    steps.

    Attributes
    ----------
    window : int
        Rolling window for |M(t)| smoothing. Default 50 — long enough to
        suppress single-step random fluctuations, short enough to fire
        within a cascade.
    threshold : float
        |M(t)| threshold, in [0, 1]. Default 0.6 chosen so that on the
        CWS substrate the heuristic τ* matches the analytic τ* within
        ±5 simulator steps on calibration trajectories.
    min_persist_steps : int
        Number of consecutive |M(t)| > threshold required to fire.
        Guards against transient spikes.
    skip_initial : int
        Don't label τ* in the first `skip_initial` steps — gives the
        market time to stabilize from initial-condition noise.
    """

    window: int = 50
    threshold: float = 0.6
    min_persist_steps: int = 3
    skip_initial: int = 100


def compute_order_parameter(action_history: np.ndarray,
                             window: int = 50) -> np.ndarray:
    """Compute |M(t)| over a rolling window.

    Parameters
    ----------
    action_history : (T, N) int8
    window : int

    Returns
    -------
    M_abs : (T,) float — rolling |mean of actions| at each step
    """
    T, N = action_history.shape
    if N == 0:
        return np.zeros(T)
    # Compute rolling mean using cumulative sum trick
    a = action_history.astype(float)
    # Per-step instantaneous mean
    inst_mean = a.mean(axis=1)
    # Rolling window mean of the instantaneous-mean
    if window <= 1:
        return np.abs(inst_mean)
    cumsum = np.concatenate([[0.0], np.cumsum(inst_mean)])
    out = np.empty(T)
    for t in range(T):
        lo = max(0, t - window + 1)
        out[t] = (cumsum[t + 1] - cumsum[lo]) / (t + 1 - lo)
    return np.abs(out)


def heuristic_tau_star(action_history: np.ndarray,
                        cfg: Optional[HeuristicConfig] = None) -> int:
    """Apply the order-parameter heuristic to label τ* on one trajectory.

    Returns
    -------
    tau_star : int  — first t at which the heuristic fires; -1 if never.
    """
    cfg = cfg or HeuristicConfig()
    M_abs = compute_order_parameter(action_history, cfg.window)

    # Find first run of length min_persist_steps where M_abs > threshold,
    # starting from skip_initial.
    above = M_abs > cfg.threshold
    run_len = 0
    for t in range(cfg.skip_initial, len(M_abs)):
        if above[t]:
            run_len += 1
            if run_len >= cfg.min_persist_steps:
                # τ* is the first t in the qualifying run
                return int(t - cfg.min_persist_steps + 1)
        else:
            run_len = 0
    return -1


# =============================================================================
# Calibration: fit threshold on ABM trajectories
# =============================================================================


def calibrate_heuristic_threshold(
    abm_trajectories: List[Dict],
    abm_tau_stars: List[int],
    candidate_thresholds: Optional[np.ndarray] = None,
    cfg: Optional[HeuristicConfig] = None,
) -> Tuple[float, Dict]:
    """Find threshold that minimizes |τ*_heuristic - τ*_analytic| on ABM
    trajectories.

    Parameters
    ----------
    abm_trajectories : list of dicts each containing 'actions' (T, N) int8
    abm_tau_stars : list of int — analytic τ* per trajectory; -1 if no
                    cascade in this run
    candidate_thresholds : array of float in (0, 1), default linspace(0.3, 0.85, 12)
    cfg : HeuristicConfig
        All other heuristic params held fixed; only `threshold` is swept.

    Returns
    -------
    best_threshold : float
    diagnostics : dict — per-threshold MAE, detection rate, etc.
    """
    if candidate_thresholds is None:
        candidate_thresholds = np.linspace(0.3, 0.85, 12)
    cfg = cfg or HeuristicConfig()

    results: Dict[float, Dict] = {}
    for thr in candidate_thresholds:
        cfg_thr = HeuristicConfig(
            window=cfg.window, threshold=float(thr),
            min_persist_steps=cfg.min_persist_steps,
            skip_initial=cfg.skip_initial,
        )
        errors: List[int] = []
        det_rate = 0
        valid_pairs = 0
        for traj, tau_a in zip(abm_trajectories, abm_tau_stars):
            tau_h = heuristic_tau_star(traj["actions"], cfg_thr)
            if tau_a >= 0 and tau_h >= 0:
                errors.append(abs(tau_h - tau_a))
                det_rate += 1
                valid_pairs += 1
            elif tau_a >= 0 and tau_h < 0:
                # Heuristic missed a real cascade — penalize heavily
                errors.append(1000)
                valid_pairs += 1
            # tau_a < 0 (no cascade): we don't penalize the heuristic for
            # also returning -1; it'd only hurt if it fires when nothing
            # happened (false positive). Track separately:
            elif tau_a < 0 and tau_h >= 0:
                errors.append(500)  # false positive penalty
                valid_pairs += 1
        mae = float(np.mean(errors)) if errors else float("inf")
        results[float(thr)] = {
            "mae": mae,
            "detection_rate": det_rate / max(valid_pairs, 1),
            "n_pairs": valid_pairs,
        }

    best_thr = min(results.keys(), key=lambda t: results[t]["mae"])
    return best_thr, {"per_threshold": results,
                       "best_threshold": best_thr,
                       "best_mae": results[best_thr]["mae"]}


# =============================================================================
# Golden hand-labeled samples
# =============================================================================


@dataclass
class GoldenSample:
    """One human-annotated cascade event in an LLM-agent trajectory.

    Fields are documented in `MAGeomHerd/golden/llm_cascades.json` schema.
    """

    sample_id: str
    description: str
    population_seed: int
    abm_seed: int
    behavioral_uniformity: float
    dominant_archetype: str
    N: int
    T: int
    decision_interval: int
    tau_star: int
    annotator: str
    annotation_notes: str = ""
    confidence: str = "high"  # high / medium / low


def load_golden_samples(path: Path) -> List[GoldenSample]:
    """Load hand-annotated samples. The JSON file is expected to be a list
    of dicts matching `GoldenSample`. Entries containing only `_schema_doc*`
    keys are treated as inline documentation and skipped."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        records = json.load(f)
    valid: List[GoldenSample] = []
    for r in records:
        # Skip schema-doc-only entries
        if all(k.startswith("_") for k in r.keys()):
            continue
        # Skip template entries explicitly marked
        if r.get("annotator") == "TEMPLATE":
            continue
        # Strip any underscore-prefixed metadata fields before constructing
        clean = {k: v for k, v in r.items() if not k.startswith("_")}
        valid.append(GoldenSample(**clean))
    return valid


def save_golden_samples(samples: List[GoldenSample], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([s.__dict__ for s in samples], f, indent=2)


# =============================================================================
# Combined τ* (heuristic + golden)
# =============================================================================


@dataclass
class CombinedTauStarConfig:
    """How to merge heuristic and golden τ* labels.

    On a given trajectory, golden takes priority if a matching golden
    sample exists (matched by population_seed + abm_seed +
    behavioral_uniformity). Otherwise, heuristic is used.
    """

    heuristic_cfg: HeuristicConfig = field(default_factory=HeuristicConfig)
    golden_path: str = "MAGeomHerd/golden/llm_cascades.json"
    golden_priority: bool = True
    flag_disagreement: bool = True
    disagreement_window: int = 10  # heuristic vs golden disagree if |Δ| > this


def _golden_match_key(sample: GoldenSample) -> Tuple[int, int, float]:
    return (sample.population_seed, sample.abm_seed,
            round(sample.behavioral_uniformity, 4))


def combined_tau_star(
    action_history: np.ndarray,
    population_seed: int,
    abm_seed: int,
    behavioral_uniformity: float,
    cfg: Optional[CombinedTauStarConfig] = None,
    golden_samples: Optional[List[GoldenSample]] = None,
) -> Dict:
    """Return the τ* annotation for one LLM-agent trajectory.

    Returns
    -------
    dict with keys:
      tau_star      : int  — the τ* value to use (heuristic or golden)
      source        : str  — 'heuristic' or 'golden'
      heuristic_tau : int
      golden_tau    : int (or None)
      disagreement  : bool — True if heuristic and golden differ by > window
                              (None if no golden match)
    """
    cfg = cfg or CombinedTauStarConfig()
    if golden_samples is None:
        golden_samples = load_golden_samples(Path(cfg.golden_path))

    h_tau = heuristic_tau_star(action_history, cfg.heuristic_cfg)
    key = (population_seed, abm_seed, round(behavioral_uniformity, 4))
    g_match = next(
        (s for s in golden_samples if _golden_match_key(s) == key),
        None,
    )
    if g_match is None:
        return {
            "tau_star": int(h_tau),
            "source": "heuristic",
            "heuristic_tau": int(h_tau),
            "golden_tau": None,
            "disagreement": None,
        }

    g_tau = g_match.tau_star
    if cfg.golden_priority:
        chosen = g_tau
        src = "golden"
    else:
        chosen = h_tau
        src = "heuristic"
    disagreement = (
        h_tau >= 0 and g_tau >= 0
        and abs(h_tau - g_tau) > cfg.disagreement_window
    )
    return {
        "tau_star": int(chosen),
        "source": src,
        "heuristic_tau": int(h_tau),
        "golden_tau": int(g_tau),
        "disagreement": bool(disagreement),
        "golden_sample_id": g_match.sample_id,
    }


# =============================================================================
# Smoke test
# =============================================================================


if __name__ == "__main__":
    print("[llm_tau_star] smoke test")

    rng = np.random.default_rng(42)
    T = 500
    N = 100

    # Synthesize an action stream with a clear cascade onset at t=200:
    # before — random ±1/0 with mostly zeros
    # after — strongly biased toward +1
    actions = np.zeros((T, N), dtype=np.int8)
    for t in range(T):
        if t < 200:
            actions[t] = rng.choice([-1, 0, 1], size=N, p=[0.2, 0.6, 0.2])
        else:
            # Cascade: 80% buyers, 10% sellers, 10% hold
            actions[t] = rng.choice([-1, 0, 1], size=N, p=[0.1, 0.1, 0.8])

    # Run heuristic
    cfg = HeuristicConfig(window=50, threshold=0.6, min_persist_steps=3,
                           skip_initial=100)
    tau_h = heuristic_tau_star(actions, cfg)
    print(f"   synthetic cascade at t=200, heuristic τ* = {tau_h}")
    assert 195 < tau_h < 260, f"expected τ* close to 200, got {tau_h}"

    # Verify pre-cascade |M(t)| stays low, post-cascade rises
    M = compute_order_parameter(actions, window=50)
    print(f"   |M(t=150)| = {M[150]:.3f}  (pre-cascade, should be < 0.3)")
    print(f"   |M(t=300)| = {M[300]:.3f}  (post-cascade, should be > 0.6)")

    # Calibration smoke: pretend we have 3 ABM trajectories with known τ*
    abm_trajs = [{"actions": actions}]
    abm_tau_stars = [200]
    best_thr, diag = calibrate_heuristic_threshold(
        abm_trajs, abm_tau_stars,
        candidate_thresholds=np.linspace(0.4, 0.8, 5),
    )
    print(f"   calibration best_threshold = {best_thr:.2f}  "
          f"(MAE = {diag['best_mae']:.1f} steps)")

    # Golden sample round-trip
    gs = GoldenSample(
        sample_id="test_001",
        description="synthetic cascade at t=200",
        population_seed=42, abm_seed=0, behavioral_uniformity=0.6,
        dominant_archetype="herder", N=N, T=T, decision_interval=5,
        tau_star=205,
        annotator="smoke_test",
        annotation_notes="manually inspected, cascade clear by t=210",
        confidence="high",
    )
    tmp = Path("/tmp/_golden_test.json")
    save_golden_samples([gs], tmp)
    reloaded = load_golden_samples(tmp)
    assert len(reloaded) == 1 and reloaded[0].tau_star == 205
    print(f"   golden round-trip OK ({tmp}, {len(reloaded)} samples)")

    # Combined τ*
    out = combined_tau_star(
        actions,
        population_seed=42, abm_seed=0, behavioral_uniformity=0.6,
        golden_samples=reloaded,
    )
    print(f"   combined: τ*={out['tau_star']}  source={out['source']}  "
          f"heuristic={out['heuristic_tau']}  golden={out['golden_tau']}  "
          f"disagreement={out['disagreement']}")
    assert out["source"] == "golden" and out["tau_star"] == 205

    # Try with no golden match
    out2 = combined_tau_star(
        actions,
        population_seed=999, abm_seed=999, behavioral_uniformity=0.0,
        golden_samples=reloaded,
    )
    print(f"   combined (no match): τ*={out2['tau_star']}  source={out2['source']}")
    assert out2["source"] == "heuristic"

    print("[llm_tau_star] smoke test PASSED")
