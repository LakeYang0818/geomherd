"""Debug LLM-agent event_t definitions vs action stream (repo-wired)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.abm.llm_agent import (  # noqa: E402
    LLMAgentSimulator,
    LLMAgentSimulatorConfig,
    SemanticCacheConfig,
)
from common.abm.llm_market_clearing import MarketClearingConfig  # noqa: E402
from common.abm.llm_client import LLMClientConfig  # noqa: E402


def _action_majority_event(actions: np.ndarray,
                           skip_initial: int,
                           majority_threshold: float,
                           persist_steps: int) -> int:
    T, _N = actions.shape
    counter = 0
    for t in range(skip_initial, T):
        row = actions[t]
        signed = np.sign(row)
        majority_share = max(
            (signed == +1).mean(),
            (signed == -1).mean(),
        )
        if majority_share >= majority_threshold:
            counter += 1
            if counter >= persist_steps:
                return t - persist_steps + 1
        else:
            counter = 0
    return -1


def _order_parameter_event(actions: np.ndarray,
                           skip_initial: int,
                           baseline_window: int = 200,
                           k_sigma: float = 2.5,
                           persist_steps: int = 3) -> int:
    M = np.sign(actions).mean(axis=1)
    start = skip_initial + baseline_window
    if M.size <= start:
        return -1
    base = M[skip_initial:skip_initial + baseline_window]
    mu = float(base.mean())
    sd = float(base.std() + 1e-9)
    thr = k_sigma * sd
    ps = max(1, int(persist_steps))
    run = 0
    for t in range(start, M.size):
        if abs(M[t] - mu) > thr:
            run += 1
            if run >= ps:
                return int(t - ps + 1)
        else:
            run = 0
    return -1


def _cumulative_drift_event(actions: np.ndarray,
                            skip_initial: int,
                            k_sigma: float = 2.0) -> int:
    M = np.sign(actions).mean(axis=1)
    cum = np.cumsum(M - M[skip_initial:skip_initial + 30].mean())
    if cum.size <= skip_initial + 50:
        return -1
    base = cum[skip_initial:skip_initial + 30]
    sd = float(base.std() + 1e-9)
    for t in range(skip_initial + 30, cum.size):
        if abs(cum[t]) > k_sigma * sd:
            return int(t)
    return -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sweep", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use-mock", action="store_true")
    ap.add_argument("--out-png", default="llm_event_diagnosis.png")
    ap.add_argument("--out-json", default="llm_event_diagnosis.json")
    ap.add_argument("--out-csv", default="llm_action_stream.csv")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    sub = cfg["substrates"]["llm_agent"]
    p = dict(sub["params"])
    p["behavioral_uniformity"] = args.sweep
    p["abm_seed"] = args.seed
    if args.use_mock:
        p["use_mock_llm"] = True

    market_block = p.pop("market", {})
    cache_block = p.pop("cache", {})
    llm_block = p.pop("llm", {})

    sim_cfg = LLMAgentSimulatorConfig(
        market_cfg=MarketClearingConfig(**market_block),
        cache_cfg=SemanticCacheConfig(**cache_block),
        llm_cfg=LLMClientConfig(**llm_block),
        **p,
    )
    sim = LLMAgentSimulator(sim_cfg)
    T = sim.cfg.T
    for t in range(T):
        sim._step_timestep(t)
    actions = np.asarray(sim.action_history, dtype=int)

    ramp = cfg.get("ramp", {})
    le = ramp.get(
        "llm_agent_event",
        {"skip_initial": 100, "majority_threshold": 0.6, "persist_steps": 5},
    )
    skip_initial = int(le["skip_initial"])
    maj_thr = float(le.get("majority_threshold", 0.6))
    persist = int(le.get("persist_steps", 5))

    e1 = _action_majority_event(actions, skip_initial, maj_thr, persist)
    e2 = _order_parameter_event(actions, skip_initial, baseline_window=200, k_sigma=2.5)
    e3 = _cumulative_drift_event(actions, skip_initial, k_sigma=2.0)

    out = {
        "sweep": args.sweep,
        "seed": args.seed,
        "use_mock": bool(sim.cfg.use_mock_llm),
        "T": T,
        "N": sim.cfg.N,
        "skip_initial": skip_initial,
        "majority_threshold": maj_thr,
        "persist_steps": persist,
        "event_t_v33b_definition_1_majority": int(e1),
        "event_t_definition_2_order_param": int(e2),
        "event_t_definition_3_cum_drift": int(e3),
        "majority_share_max": float(
            np.max(np.maximum((np.sign(actions) == +1).mean(axis=1),
                              (np.sign(actions) == -1).mean(axis=1)))
        ),
        "M_final": float(np.sign(actions[-1]).mean()),
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    np.savetxt(args.out_csv, actions, fmt="%d", delimiter=",")
    print(f"→ wrote {args.out_json}")
    print(f"→ wrote {args.out_csv}")

    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    M = np.sign(actions).mean(axis=1)
    ax[0].plot(M, color="C0", label="M(t)")
    ax[0].axhline(0, color="k", linewidth=0.5)
    ax[0].axvline(skip_initial, color="C3", linestyle=":", label="skip_initial")
    for label, e, color in (
        ("majority", e1, "C2"),
        ("order-param", e2, "C4"),
        ("cum-drift", e3, "C5"),
    ):
        if e >= 0:
            ax[0].axvline(e, color=color, linestyle="--", label=f"{label} t={e}")
    ax[0].set_ylabel("M(t)")
    ax[0].legend(loc="best", fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].imshow(actions.T, aspect="auto", cmap="RdBu_r",
                 vmin=-1, vmax=1, interpolation="nearest")
    ax[1].set_ylabel("agent")
    ax[1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=140)
    print(f"→ wrote {args.out_png}")


if __name__ == "__main__":
    main()
