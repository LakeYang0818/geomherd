"""
curvature_sign_decomposition.py — sign-decomposed Ricci curvature signals.

Theoretical basis
------------------
The discrete Ollivier-Ricci curvature κ_OR(e) on edge e takes values in
[-1, 1] with a load-bearing community/bridge interpretation
(Sia, Jonckheere & Bogdan 2019; Ni, Lin, Luo & Gao 2019):

    "positively curved edges are 'well connected' [and] negatively
     curved edges could be interpreted as 'bridges' between communities
     and cutting them would isolate the network flow between communities."
                                              — Sia, Jonckheere, Bogdan 2019

Translated to the agent interaction graph this gives:

    κ̄^+(t) = mean of POSITIVELY curved edges
                = "how tight are agent CLIQUES forming" (HERDING signal)
                ↔ Bikhchandani-Hirshleifer-Welch 1992 information cascade

    f^-(t)  = fraction of edges below fixed threshold τ_neg (e.g. -0.4)
                = "how prominent are agent-graph BRIDGE edges"
                ↔ Allen-Gale 2000 / Acemoglu et al. 2015 contagion channel

The two channels are NOT redundant: the first describes WITHIN-cluster
agreement crystallisation, the second describes BETWEEN-cluster fragility.

Outputs per snapshot t:
    1. kappa_bar(t)       — mean of all edges (the existing scalar)
    2. kappa_pos_mean(t)   — mean of {κ_e : κ_e > 0}                 [HERDING]
    3. kappa_neg_mean(t)   — mean of {κ_e : κ_e < 0}
    4. f_neg_decile(t)     — fraction in bottom decile (per-snapshot)
    5. f_below_fixed(t)    — fraction below fixed τ_neg              [CONTAGION]
    6. f_above_fixed(t)    — fraction above fixed τ_pos
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------------
# Per-snapshot decomposition
# ----------------------------------------------------------------------------

def decompose_curvature_per_snapshot(
    edge_curvatures: np.ndarray,
    decile_q: float = 0.1,
) -> Dict[str, Any]:
    """Decompose a per-edge curvature array at one time snapshot."""
    arr = np.asarray(edge_curvatures, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return {
            "kappa_bar": float("nan"),
            "kappa_pos_mean": float("nan"),
            "kappa_neg_mean": float("nan"),
            "f_pos_decile": float("nan"),
            "f_neg_decile": float("nan"),
            "n_edges": 0,
        }
    pos = arr[arr > 0]
    neg = arr[arr < 0]
    q_lo = float(np.quantile(arr, decile_q))
    q_hi = float(np.quantile(arr, 1.0 - decile_q))
    return {
        "kappa_bar": float(np.mean(arr)),
        "kappa_pos_mean": float(np.mean(pos)) if pos.size > 0 else float("nan"),
        "kappa_neg_mean": float(np.mean(neg)) if neg.size > 0 else float("nan"),
        "f_pos_decile": float(np.mean(arr >= q_hi)),
        "f_neg_decile": float(np.mean(arr <= q_lo)),
        "n_edges": int(n),
        "kappa_q_lo": q_lo,
        "kappa_q_hi": q_hi,
    }


# ----------------------------------------------------------------------------
# Trace-level decomposition
# ----------------------------------------------------------------------------

def decompose_curvature_trace(
    edge_curvature_snapshots: Sequence[np.ndarray],
    decile_q: float = 0.1,
    fixed_neg_threshold: Optional[float] = -0.4,
    fixed_pos_threshold: Optional[float] = +0.4,
) -> Dict[str, np.ndarray]:
    """
    Decompose a sequence of per-edge curvature arrays into 5+ channel traces.

    The fixed-threshold versions (`f_below_fixed`, `f_above_fixed`) are the
    informative signals over time: per-snapshot decile fractions are
    constant by construction (always equal to decile_q).
    """
    T = len(edge_curvature_snapshots)
    out_keys = [
        "kappa_bar", "kappa_pos_mean", "kappa_neg_mean",
        "f_pos_decile", "f_neg_decile", "n_edges",
    ]
    if fixed_neg_threshold is not None:
        out_keys.append("f_below_fixed")
    if fixed_pos_threshold is not None:
        out_keys.append("f_above_fixed")

    out = {k: np.full(T, np.nan, dtype=np.float64) for k in out_keys}

    for t, snap in enumerate(edge_curvature_snapshots):
        d = decompose_curvature_per_snapshot(snap, decile_q=decile_q)
        for k in ["kappa_bar", "kappa_pos_mean", "kappa_neg_mean",
                  "f_pos_decile", "f_neg_decile"]:
            out[k][t] = d[k]
        out["n_edges"][t] = float(d["n_edges"])
        arr = np.asarray(snap, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if fixed_neg_threshold is not None and arr.size:
            out["f_below_fixed"][t] = float(np.mean(arr <= fixed_neg_threshold))
        if fixed_pos_threshold is not None and arr.size:
            out["f_above_fixed"][t] = float(np.mean(arr >= fixed_pos_threshold))

    return out


# ----------------------------------------------------------------------------
# Two-channel detector
# ----------------------------------------------------------------------------

@dataclass
class TwoChannelDetector:
    """
    Two-channel detector monitoring HERDING and CONTAGION separately.

    Channel 1 — herding:
        signal: kappa_pos_mean (mean of positively-curved edges)
        rule:   upward CUSUM on rolling baseline
        fires when within-clique agreement crystallises

    Channel 2 — contagion:
        signal: f_below_fixed (bridge density at fixed τ_neg)
        rule:   upward CUSUM (more bridges = more contagion risk)
        fires when bridge edges emerge above baseline

    Reports both channels separately (so we can analyse which fired)
    and an OR/AND composite for a single alarm time.
    """
    herd_k: float = 0.5
    herd_h: float = 10.0
    bridge_k: float = 0.5
    bridge_h: float = 10.0
    baseline_window: int = 200
    composite_policy: Optional[str] = "or"   # "or" / "and" / None

    def _cusum_alarm_t(
        self, x: np.ndarray, k: float, h: float, direction: str
    ) -> Optional[int]:
        """Inlined one-sided CUSUM alarm time (avoids circular import)."""
        T = x.size
        if T <= self.baseline_window:
            return None
        S = 0.0
        for t in range(self.baseline_window, T):
            base = x[max(0, t - self.baseline_window):t]
            base = base[np.isfinite(base)]
            if base.size < self.baseline_window // 2:
                continue
            mu = float(np.mean(base))
            sd = float(np.std(base))
            if sd < 1e-12 or not np.isfinite(x[t]):
                continue
            zt = (x[t] - mu) / sd
            S = max(0.0, S + ((zt - k) if direction == "up" else (-zt - k)))
            if S >= h:
                return int(t)
        return None

    def compute(
        self,
        kappa_pos_mean_trace: np.ndarray,
        bridge_density_trace: np.ndarray,
    ) -> Dict[str, Optional[int]]:
        a_herd = self._cusum_alarm_t(
            np.asarray(kappa_pos_mean_trace, dtype=np.float64),
            k=self.herd_k, h=self.herd_h, direction="up",
        )
        a_bridge = self._cusum_alarm_t(
            np.asarray(bridge_density_trace, dtype=np.float64),
            k=self.bridge_k, h=self.bridge_h, direction="up",
        )
        out: Dict[str, Optional[int]] = {
            "herding_alarm": a_herd,
            "contagion_alarm": a_bridge,
        }
        if self.composite_policy is None:
            return out
        if self.composite_policy == "or":
            valid = [a for a in (a_herd, a_bridge) if a is not None]
            out["composite_alarm"] = min(valid) if valid else None
        elif self.composite_policy == "and":
            if a_herd is None or a_bridge is None:
                out["composite_alarm"] = None
            else:
                out["composite_alarm"] = max(a_herd, a_bridge)
        else:
            raise ValueError(f"unknown policy {self.composite_policy!r}")
        return out


# ----------------------------------------------------------------------------
# Smoke test
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    T = 1500
    event_t = 1000
    drift_start = event_t - 300

    # Synthetic per-snapshot edges:
    # pre-drift: edges ~ Beta(2,2) shifted to [-0.5, +0.5]
    # drift: bifurcate — bottom-decile pulled more negative (bridges form),
    #                    top-decile pushed more positive (cliques tighten)
    snaps = []
    for t in range(T):
        n_e = 200
        edges = (rng.beta(2, 2, size=n_e) - 0.5) * 0.5
        if t >= drift_start:
            mass = min(1.0, (t - drift_start) / 300.0)
            bottom = np.argsort(edges)[: int(n_e * 0.15)]
            edges[bottom] -= 0.6 * mass
            top = np.argsort(edges)[-int(n_e * 0.15) :]
            edges[top] += 0.4 * mass
        snaps.append(edges)

    decomposed = decompose_curvature_trace(
        snaps, decile_q=0.1,
        fixed_neg_threshold=-0.4, fixed_pos_threshold=+0.4,
    )

    print(f"T={T}, drift_start={drift_start}, event_t={event_t}\n")
    for k, v in decomposed.items():
        pre = float(np.nanmean(v[:drift_start]))
        post = float(np.nanmean(v[drift_start:event_t]))
        print(f"  {k:18s} pre={pre:+.4f}  drift={post:+.4f}  Δ={post-pre:+.4f}")

    print()
    det = TwoChannelDetector(
        herd_k=0.5, herd_h=10.0, bridge_k=0.5, bridge_h=10.0,
        baseline_window=200, composite_policy="or",
    )
    alarms = det.compute(
        kappa_pos_mean_trace=decomposed["kappa_pos_mean"],
        bridge_density_trace=decomposed["f_below_fixed"],
    )
    for ch, a in alarms.items():
        if a is None:
            print(f"  {ch:18s} NO ALARM")
        else:
            lead = event_t - a
            print(f"  {ch:18s} alarm @ t={a:4d}, lead={lead:+4d}")
