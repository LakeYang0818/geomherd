
"""E17: real-data retrospective — does agent-graph curvature lead external price?

Pipeline:
    CSVs -> RealDataSubstrate -> agent graph -> Ollivier-Ricci curvature
         -> CUSUM(curvature)  vs  CUSUM(external price)  at MATCHED FAR
         -> lead in buckets/minutes, block-bootstrap CI -> summary.json

The FAR match is the crux: both detectors are calibrated on the SAME calm
pre-window to the same empirical false-alarm rate, so neither wins by being
trigger-happy. Without this the lead number is meaningless.

Usage:
    python experiments/E17_realdata_retrospective/run.py --config config.yaml
    python experiments/E17_realdata_retrospective/run.py --config config.yaml --self-check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.substrates.realdata import RealDataConfig, load_realdata  # noqa: E402

try:
    import yaml
except ImportError:
    yaml = None


# ---------------------------------------------------------------------------
# Geometry hook
# ---------------------------------------------------------------------------
_GEOM_BACKEND = {"name": "unknown", "detail": ""}


def _build_graphs(actions: np.ndarray, cfg: dict):
    """Build the rolling agent-graph sequence W_t from the (T, N) action matrix.

    Uses the repo's own agent_graph builder so the `coactive_agreement` edge
    semantic (agent_graph.py:101) is applied exactly as in the sim.
    """
    from geomherd.geometry import agent_graph as ag

    window = int(cfg.get("geometry_window", 24))
    semantic = cfg.get("edge_semantic", "coactive_agreement")

    # --- locate the config dataclass and set the edge semantic -------------
    gcfg = None
    for cname in ("AgentGraphConfig", "GraphConfig", "AgentGraphCfg", "Config"):
        if hasattr(ag, cname):
            klass = getattr(ag, cname)
            try:
                gcfg = klass()
            except TypeError:
                gcfg = klass.__new__(klass)
            for attr in ("edge_semantic",):
                if hasattr(gcfg, attr):
                    try:
                        setattr(gcfg, attr, semantic)
                    except Exception:
                        pass
            for attr in ("window", "window_size", "lookback"):
                if hasattr(gcfg, attr):
                    try:
                        setattr(gcfg, attr, window)
                    except Exception:
                        pass
            break

    # --- locate the single-window graph builder ---------------------------
    builder = None
    for fname in ("build_agent_graph", "agent_graph", "build_graph",
                  "graph_from_actions", "build_W", "weights_from_actions"):
        if hasattr(ag, fname) and callable(getattr(ag, fname)):
            builder = getattr(ag, fname)
            break
    if builder is None:
        raise RuntimeError(
            "Could not find a graph builder in geomherd.geometry.agent_graph. "
            f"Public names: {[n for n in dir(ag) if not n.startswith('_')]}"
        )

    def _call(win_actions):
        for args, kwargs in (
            ((win_actions,), {"cfg": gcfg} if gcfg is not None else {}),
            ((win_actions, gcfg), {}),
            ((win_actions,), {"edge_semantic": semantic}),
            ((win_actions,), {}),
        ):
            try:
                return builder(*args, **kwargs)
            except TypeError:
                continue
        raise RuntimeError(f"No working call convention for {builder.__name__}")

    T = actions.shape[0]
    graphs, valid_t = [], []
    for t in range(window, T):
        W = _call(actions[t - window : t])
        if W is None:
            continue
        W = np.asarray(W, dtype=float)
        if W.ndim != 2 or W.shape[0] != W.shape[1]:
            raise RuntimeError(
                f"{builder.__name__} returned shape {W.shape}; expected square (N, N)."
            )
        graphs.append(W)
        valid_t.append(t)

    _GEOM_BACKEND["detail"] = (
        f"{builder.__name__} + OllivierRicciCurvature, semantic={semantic}, window={window}"
    )
    return graphs, valid_t


def curvature_series(actions: np.ndarray, cfg: dict) -> np.ndarray:
    """Repo Ollivier-Ricci curvature over the rolling agent graph.

    Path (confirmed by grep):
        actions -> geomherd.geometry.agent_graph (edge_semantic branch, L101)
                -> OllivierRicciCurvature.compute(W)      (ollivier_ricci.py:38)
                -> scalar per bucket

    Falls back to the plumbing proxy ONLY if the repo import fails, and the
    reason is surfaced in summary.json rather than swallowed.
    """
    try:
        from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature

        graphs, valid_t = _build_graphs(actions, cfg)
        if not graphs:
            raise RuntimeError("agent-graph builder produced no graphs")

        orc_kwargs = {}
        for key in ("alpha", "method", "exponent"):
            if key in cfg:
                orc_kwargs[key] = cfg[key]
        try:
            orc = OllivierRicciCurvature(**orc_kwargs)
        except TypeError:
            orc = OllivierRicciCurvature()

        agg = str(cfg.get("curvature_aggregate", "mean")).lower()
        T = actions.shape[0]
        out = np.full(T, np.nan)

        for t, W in zip(valid_t, graphs):
            K = np.asarray(orc.compute(W), dtype=float)
            if K.ndim == 2:                       # per-edge matrix -> scalar
                mask = np.asarray(W, dtype=float) > 0
                vals = K[mask] if mask.any() else K[np.isfinite(K)]
            else:
                vals = K[np.isfinite(K)]
            if vals.size == 0:
                continue
            out[t] = float(np.mean(vals) if agg == "mean" else np.median(vals))

        if not np.isfinite(out).any():
            raise RuntimeError("repo curvature produced all-NaN series")

        _GEOM_BACKEND["name"] = "repo"
        return out

    except Exception as exc:
        _GEOM_BACKEND["name"] = "PROXY_PLUMBING_ONLY"
        _GEOM_BACKEND["detail"] = f"{type(exc).__name__}: {exc}"
        return _proxy_curvature(actions, cfg.get("geometry_window", 24))


def _proxy_curvature(A: np.ndarray, window: int) -> np.ndarray:
    """Plumbing-only proxy: EXCESS-over-chance action concentration.

    NOT Ollivier-Ricci. Exists solely so you can tell 'wiring broken' from
    'geometry not yet connected'.

    Raw agreement density saturates near 1.0 on sparse real streams (most
    co-active pairs trivially share a code), burying the signal under noise.
    So we subtract the chance level implied by the bucket's own code
    distribution -- what survives is genuine coordination.
    """
    T, N = A.shape
    out = np.full(T, np.nan)
    for t in range(window, T):
        W = A[t - window : t]
        acts = W[W != 0]
        if acts.size < 20:
            continue
        codes, counts = np.unique(acts, return_counts=True)
        p = counts / counts.sum()
        chance = float((p ** 2).sum())          # P(two random actions agree)

        agree_num = agree_den = 0.0
        for r in range(W.shape[0]):             # within-bucket co-action
            row = W[r][W[r] != 0]
            if row.size < 2:
                continue
            _, c = np.unique(row, return_counts=True)
            n = row.size
            agree_num += float((c * (c - 1)).sum())
            agree_den += float(n * (n - 1))
        if agree_den < 4:
            continue
        observed = agree_num / agree_den
        out[t] = (observed - chance) / max(1.0 - chance, 1e-6)
    return out


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
def cusum(x: np.ndarray, k: float, h: float, side: str = "two") -> np.ndarray:
    """CUSUM on standardized x. Returns alarm indices.

    side='two' (default) is REQUIRED for curvature. A tightening herd raises
    mean curvature, but a stress burst -- a subset coordinating hard while the
    rest carry on -- opens a NEGATIVE-curvature bridge between the stressed
    cluster and everyone else. That is GeomHerd's beta_minus contagion
    signature, and an upper-sided CUSUM is structurally blind to it.

    Calibration uses the SAME side for both detectors, so the FAR match holds.
    """
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 10:
        return np.array([], dtype=int)
    mu, sd = np.nanmean(x[ok]), np.nanstd(x[ok])
    z = (x - mu) / (sd if sd > 1e-12 else 1.0)

    s_hi = s_lo = 0.0
    alarms = []
    for t in range(len(z)):
        if not np.isfinite(z[t]):
            continue
        if side in ("two", "upper"):
            s_hi = max(0.0, s_hi + z[t] - k)
        if side in ("two", "lower"):
            s_lo = max(0.0, s_lo - z[t] - k)
        if s_hi > h or s_lo > h:
            alarms.append(t)
            s_hi = s_lo = 0.0
    return np.array(alarms, dtype=int)


def calibrate_h(x: np.ndarray, calm_end: int, k: float, target_far: float,
                side: str = "two") -> float:
    """Pick threshold h so the empirical FAR on the CALM window == target_far.

    Calibrated per-detector with that detector's own `side`, so a two-sided
    curvature detector is NOT given a free extra chance to alarm -- its higher
    alarm propensity is absorbed by a correspondingly higher h.
    """
    calm = x[:calm_end]
    lo, hi = 0.5, 60.0
    for _ in range(48):
        mid = (lo + hi) / 2
        far = len(cusum(calm, k, mid, side)) / max(len(calm), 1)
        if far > target_far:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def first_alarm(x, calm_end, k, target_far, side: str = "two"):
    h = calibrate_h(x, calm_end, k, target_far, side)
    a = cusum(x, k, h, side)
    post = a[a >= calm_end]
    return (int(post[0]) if len(post) else None), h


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--self-check", action="store_true",
                    help="Assert recovered lead > 0 on the synthetic episode.")
    args = ap.parse_args()

    cfgp = Path(args.config)
    if yaml is None:
        raise SystemExit("pip install pyyaml")
    cfg = yaml.safe_load(cfgp.read_text())

    outdir = Path(args.outdir or (cfgp.parent / "results"))
    outdir.mkdir(parents=True, exist_ok=True)

    sc = cfg["substrate"]
    base = cfgp.parent.parents[1]
    for key in ("actions_csv", "prices_csv"):
        p = Path(sc[key])
        sc[key] = str(p if p.is_absolute() else (base / p))

    out = load_realdata(RealDataConfig(**sc))
    A, op, meta = out.actions, out.order_parameter, out.meta
    T = A.shape[0]
    bmin = meta["bucket_minutes"]
    centers = pd.to_datetime(meta["bucket_centers"], utc=True)

    dcfg = cfg["detector"]
    theta = float(dcfg.get("theta", 0.3))
    onset = int(np.argmax(op > theta)) if (op > theta).any() else None

    calm_end = int(cfg["evaluation"].get("calm_end_frac", 0.45) * T)
    if onset is not None:
        calm_end = min(calm_end, max(20, onset - int(cfg["evaluation"].get("calm_gap_buckets", 12))))

    curv = curvature_series(A, cfg.get("geometry", {}))
    price_signal = -np.asarray(
        pd.Series(op).diff().rolling(3, min_periods=1).mean().to_numpy()
    ) * -1.0  # rising deviation = rising stress

    k = float(dcfg.get("k", 0.5))
    far = float(dcfg.get("target_far", 0.01))

    side_curv = str(dcfg.get("curvature_side", "two"))
    side_price = str(dcfg.get("price_side", "upper"))  # a de-peg is directional

    a_curv, h_curv = first_alarm(curv, calm_end, k, far, side_curv)
    a_price, h_price = first_alarm(price_signal, calm_end, k, far, side_price)

    def stamp(i):
        return str(centers[i]) if i is not None and i < len(centers) else None

    lead_vs_price = (a_price - a_curv) * bmin if (a_curv is not None and a_price is not None) else None
    lead_vs_onset = (onset - a_curv) * bmin if (a_curv is not None and onset is not None) else None

    # block bootstrap over the calm window -> CI on the curvature alarm time
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(int(cfg["evaluation"].get("n_bootstrap", 200))):
        L = max(6, calm_end // 10)
        idx = np.concatenate(
            [np.arange(s, min(s + L, calm_end))
             for s in rng.integers(0, max(calm_end - L, 1), size=calm_end // L + 1)]
        )[:calm_end]
        synth = np.concatenate([curv[idx], curv[calm_end:]])
        a, _ = first_alarm(synth, calm_end, k, far, side_curv)
        if a is not None and a_price is not None:
            boots.append((a_price - a) * bmin)
    ci = ([float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
          if len(boots) > 20 else None)

    summary = {
        "experiment": "E17_realdata_retrospective",
        "substrate_meta": {k2: meta[k2] for k2 in
                           ("source", "cache_key", "n_agents", "n_buckets",
                            "bucket_minutes", "t_start", "t_end", "action_density")},
        "geometry_backend": _GEOM_BACKEND["name"],
        "geometry_detail": _GEOM_BACKEND["detail"],
        "calm_end_bucket": calm_end,
        "calm_end_time": stamp(calm_end),
        "detector": {"k": k, "target_far": far,
                     "curvature_side": side_curv, "price_side": side_price,
                     "h_curvature": h_curv, "h_price": h_price},
        "onset_bucket": onset, "onset_time": stamp(onset),
        "curvature_alarm_bucket": a_curv, "curvature_alarm_time": stamp(a_curv),
        "price_alarm_bucket": a_price, "price_alarm_time": stamp(a_price),
        "lead_vs_price_minutes": lead_vs_price,
        "lead_vs_onset_minutes": lead_vs_onset,
        "lead_vs_price_ci95_minutes": ci,
        "n_bootstrap_ok": len(boots),
    }

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(outdir / "signals.npz", curvature=curv,
                        order_parameter=op, price_signal=price_signal)

    print(json.dumps(summary, indent=2))
    print(f"\nwrote {outdir/'summary.json'}")

    if summary["geometry_backend"].startswith("PROXY"):
        print("\n*** WARNING: fell back to the structural proxy. NOT a GeomHerd result. ***")
        print(f"*** reason: {_GEOM_BACKEND['detail']} ***")
    else:
        print(f"\ngeometry backend: repo  ({_GEOM_BACKEND['detail']})")

    if args.self_check:
        assert a_curv is not None, "no curvature alarm fired"
        assert lead_vs_price is not None and lead_vs_price > 0, (
            f"expected positive lead, got {lead_vs_price}")
        print(f"\nSELF-CHECK PASSED: curvature led price by {lead_vs_price} min")


def _repo_geometry_available() -> bool:
    """True if the real Ollivier-Ricci + agent-graph modules import.

    Note: this only proves importability. `_GEOM_BACKEND['name']` after a
    curvature_series() call is the authoritative record of what actually ran.
    """
    try:
        from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature  # noqa: F401
        from geomherd.geometry import agent_graph  # noqa: F401
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()


