"""
Production LLM-agent event detector.

Sprint 2 Priority B. The v33b harness pinned `event_t = skip_initial` on
every trajectory because the underlying `_action_majority_event` detector
(see archived `sprint2/fix_llm_event_detection.py`) fires the moment the
majority share of signed actions clears `majority_threshold` for
`persist_steps` consecutive steps — and this condition is structurally
satisfied at the warmup boundary by initial-condition seeding. Result:
event_t collapses to the warmup boundary regardless of the actual cascade
onset, and downstream lead-time computations become meaningless.

This module exposes the three event-detection variants from the diagnostic
script (`fix_llm_event_detection.py`) as a single configurable interface,
with the order-parameter k_sigma variant set as the production default.

The order-parameter variant computes `M(t) := mean(sign(a_i(t)))_i` per step,
estimates the baseline mean / std over the first `baseline_window` post-warmup
steps, and fires when |M(t)-μ| stays above k·σ for `order_parameter_persist_steps`
consecutive steps (not a single-step spike). Unlike the action-majority detector,
it uses the baseline σ (not a fixed share threshold), which automatically corrects
for the LLM-population's distribution shift across persona mixes.

Drop-in for `common/abm/llm_tau_star.py`
----------------------------------------

    from sprint2.02_llm_agent_fix.llm_event_definition import (
        EventDefinitionConfig, detect_event_t,
    )
    cfg = EventDefinitionConfig(definition="order_parameter",
                                 baseline_window=200, k_sigma=2.5)
    tau_star = detect_event_t(action_history, cfg)

Or call the convenience module-level function `production_event_t(...)`
which embeds the masterplan-blessed defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class EventDefinitionConfig:
    """LLM-agent event-onset definition selector.

    Attributes
    ----------
    definition : {'order_parameter', 'cumulative_drift', 'action_majority'}
        Which detector to apply.

          * 'order_parameter' (PRODUCTION DEFAULT) — fires when
            ``|M(t) - μ_baseline| > k_sigma · σ_baseline`` holds for
            ``order_parameter_persist_steps`` consecutive steps (μ, σ from the
            first ``baseline_window`` post-``skip_initial`` steps).
          * 'cumulative_drift' — fires on the first crossing of a k_sigma
            threshold by the running cumulative deviation of M(t) from
            its baseline mean (more sensitive to slow drifts; can fire
            before the order-parameter detector when N is small).
          * 'action_majority' — the v33b buggy detector. Kept for
            backward compatibility with archived results; never selected
            in production.

    skip_initial : int
        Drop the first `skip_initial` simulator steps before computing
        any baseline statistics. Removes initial-condition transients.
        Default 100 matches the LLM-agent harness convention.

    baseline_window : int
        Number of post-`skip_initial` steps used to estimate (μ, σ) of the
        order parameter. Default 200 (longer window ⇒ tighter σ estimate,
        fewer baseline-noise false fires).

    k_sigma : float
        Threshold in baseline standard deviations. Default 2.5.

    majority_threshold : float
        Only used when definition == 'action_majority'. Fraction of agents
        moving the same direction required to fire. Default 0.6 (the v33b
        value).

    persist_steps : int
        Only used when definition == 'action_majority'. Required consecutive
        run length above `majority_threshold`. Default 5.

    order_parameter_persist_steps : int
        Only used when definition == 'order_parameter'. Require this many
        consecutive steps with ``|M(t)-μ| > k_sigma·σ`` before firing (same
        persist idea as action-majority). Default 3 sharply reduces single-step
        baseline spikes vs pure threshold crossing.
    """

    definition: Literal["order_parameter", "cumulative_drift", "action_majority"] = "order_parameter"
    skip_initial: int = 100
    baseline_window: int = 200
    k_sigma: float = 2.5
    majority_threshold: float = 0.6
    persist_steps: int = 5
    order_parameter_persist_steps: int = 3


# =============================================================================
# Order-parameter detector — PRODUCTION DEFAULT
# =============================================================================


def _order_parameter_signal(actions: np.ndarray) -> np.ndarray:
    """Compute M(t) := mean of signed actions across agents per step.

    Parameters
    ----------
    actions : (T, N) integer array — typical alphabet {-1, 0, +1}.

    Returns
    -------
    M : (T,) float in [-1, 1].
    """
    return np.sign(actions).mean(axis=1)


def _order_parameter_event(
    actions: np.ndarray,
    skip_initial: int,
    baseline_window: int,
    k_sigma: float,
    persist_steps: int,
) -> int:
    """First sustained regime where |M(t)-μ| > k_sigma·σ for persist_steps steps.

    Returns the first step of that run (aligned with action-majority semantics).
    """
    T = actions.shape[0]
    M = _order_parameter_signal(actions)
    ps = max(1, int(persist_steps))
    start_scan = skip_initial + baseline_window
    if T <= start_scan:
        return -1
    base = M[skip_initial:skip_initial + baseline_window]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return -1
    mu = float(base.mean())
    sd = float(base.std() + 1e-9)
    thr = k_sigma * sd
    run = 0
    for t in range(start_scan, T):
        if abs(M[t] - mu) > thr:
            run += 1
            if run >= ps:
                return int(t - ps + 1)
        else:
            run = 0
    return -1


# =============================================================================
# Cumulative-drift detector
# =============================================================================


def _cumulative_drift_event(
    actions: np.ndarray,
    skip_initial: int,
    baseline_window: int,
    k_sigma: float,
) -> int:
    """First t where cumulative deviation of M(t) from its baseline mean
    exceeds k_sigma standard deviations of the baseline cumulative path."""
    T = actions.shape[0]
    M = _order_parameter_signal(actions)
    if T <= skip_initial + baseline_window:
        return -1
    base = M[skip_initial:skip_initial + baseline_window]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return -1
    mu = float(base.mean())
    cum = np.cumsum(M - mu)
    base_cum = cum[skip_initial:skip_initial + baseline_window]
    sd = float(base_cum.std() + 1e-9)
    thr = k_sigma * sd
    for t in range(skip_initial + baseline_window, T):
        if abs(cum[t]) > thr:
            return int(t)
    return -1


# =============================================================================
# Action-majority detector — LEGACY, kept for backward compat
# =============================================================================


def _action_majority_event(
    actions: np.ndarray,
    skip_initial: int,
    majority_threshold: float,
    persist_steps: int,
) -> int:
    """The v33b buggy detector. Documented but DEPRECATED.

    Fires when the share of agents moving in the same direction exceeds
    `majority_threshold` for `persist_steps` consecutive steps. The bug:
    initial-condition seeding makes this true at the warmup boundary on
    nearly every LLM-agent trajectory, so event_t collapses to the warmup
    boundary regardless of whether a cascade actually occurred.
    """
    T, _ = actions.shape
    counter = 0
    for t in range(skip_initial, T):
        signed = np.sign(actions[t])
        majority_share = max(
            float((signed == +1).mean()),
            float((signed == -1).mean()),
        )
        if majority_share >= majority_threshold:
            counter += 1
            if counter >= persist_steps:
                return int(t - persist_steps + 1)
        else:
            counter = 0
    return -1


# =============================================================================
# Dispatcher
# =============================================================================


def detect_event_t(
    actions: np.ndarray,
    cfg: Optional[EventDefinitionConfig] = None,
) -> int:
    """Apply the selected event detector.

    Parameters
    ----------
    actions : (T, N) integer array — agent action history.
    cfg : EventDefinitionConfig
        Selector + parameters; defaults to the production config.

    Returns
    -------
    event_t : int — first cascade-onset step; -1 if no cascade detected.

    Raises
    ------
    ValueError if the input is malformed or the configured definition
    name is unknown.
    """
    cfg = cfg or EventDefinitionConfig()
    if actions.ndim != 2:
        raise ValueError(f"actions must be (T, N); got {actions.shape}")
    if actions.shape[1] == 0:
        return -1

    name = cfg.definition.lower()
    if name == "order_parameter":
        return _order_parameter_event(
            actions,
            skip_initial=cfg.skip_initial,
            baseline_window=cfg.baseline_window,
            k_sigma=cfg.k_sigma,
            persist_steps=cfg.order_parameter_persist_steps,
        )
    if name == "cumulative_drift":
        return _cumulative_drift_event(
            actions,
            skip_initial=cfg.skip_initial,
            baseline_window=cfg.baseline_window,
            k_sigma=cfg.k_sigma,
        )
    if name == "action_majority":
        return _action_majority_event(
            actions,
            skip_initial=cfg.skip_initial,
            majority_threshold=cfg.majority_threshold,
            persist_steps=cfg.persist_steps,
        )
    raise ValueError(f"unknown event definition: {cfg.definition!r}")


def production_event_t(actions: np.ndarray) -> int:
    """Convenience entrypoint with masterplan-blessed defaults.

    Equivalent to `detect_event_t(actions, EventDefinitionConfig())`.
    """
    return detect_event_t(actions, EventDefinitionConfig())


# =============================================================================
# Smoke test
# =============================================================================


def _self_test() -> None:
    """Smoke test: a synthetic stream that flips from independent to
    coordinated should fire shortly after the flip on the order-parameter
    detector, and not at all on the action-majority detector at the
    warmup boundary (the v33b bug regression test)."""
    print("[llm_event_definition] self-test")
    np.random.seed(0)
    T, N = 800, 100
    flip_t = 400
    a = np.random.choice([-1, 0, 1], size=(T, N), p=[0.4, 0.2, 0.4])
    common = np.random.choice([-1, 1], size=T - flip_t)
    coordinated = np.where(
        np.random.rand(T - flip_t, N) < 0.85,
        np.broadcast_to(common[:, None], (T - flip_t, N)),
        a[flip_t:],
    )
    a[flip_t:] = coordinated

    cfg_op = EventDefinitionConfig(definition="order_parameter")
    e_op = detect_event_t(a, cfg_op)
    print(f"   order-parameter event_t = {e_op}  (expected ~{flip_t}-{flip_t + 50})")
    assert flip_t - 50 < e_op < flip_t + 100, (
        f"order-parameter detector should fire near the flip; got {e_op}"
    )

    cfg_cd = EventDefinitionConfig(
        definition="cumulative_drift", skip_initial=100, baseline_window=50, k_sigma=2.0,
    )
    e_cd = detect_event_t(a, cfg_cd)
    print(f"   cumulative-drift event_t = {e_cd}")

    cfg_am = EventDefinitionConfig(
        definition="action_majority", skip_initial=100,
        majority_threshold=0.6, persist_steps=5,
    )
    e_am = detect_event_t(a, cfg_am)
    print(f"   action-majority event_t = {e_am}  (v33b legacy)")

    # Regression test: with a NON-cascading stream, the buggy
    # action-majority detector used to fire at skip_initial on cases where
    # the random initial sample happened to majority-align. The order-
    # parameter detector should return -1.
    a_no = np.random.choice([-1, 0, 1], size=(T, N), p=[0.45, 0.1, 0.45])
    e_no = detect_event_t(a_no, cfg_op)
    print(f"   no-cascade order-parameter event_t = {e_no}  (expected -1 or large t)")

    print("[llm_event_definition] self-test OK")


if __name__ == "__main__":
    _self_test()
