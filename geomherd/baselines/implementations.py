"""The comparator slate.

Grouped by what they read, because that is what determines which of them can
run on which substrate -- and the capability gap is part of the claim.
"""

from __future__ import annotations

import numpy as np

from geomherd.baselines.registry import BaselineSpec, register
from geomherd.detectors.scheffer_csd import lag1_autocorr
from geomherd.geometry.correlation_graph import CorrelationGraphConfig, build_correlation_graph
from geomherd.geometry.csad_bridge import csad
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature, augmented_forman_ricci


def _windows(T: int, window: int, snap_every: int):
    t = window
    while t <= T:
        yield t
        t += snap_every


def csad_cck_signal(ctx) -> np.ndarray:
    """Rolling CCK gamma_2: more negative = more herding, so negate for an up-detector."""
    R = ctx["returns"]
    out = []
    for t in _windows(R.shape[0], ctx["window"], ctx["snap_every"]):
        w = R[t - ctx["window"]:t]
        y = csad(w)
        rm = w.mean(axis=1)
        X = np.column_stack([np.ones(rm.size), np.abs(rm), rm ** 2])
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            out.append(-float(beta[2]))
        except Exception:
            out.append(0.0)
    return np.asarray(out, dtype=float)


def lsv_signal(ctx) -> np.ndarray:
    """Lakonishok-Shleifer-Vishny herding measure from signed trade counts."""
    tr = ctx["trades"]
    out = []
    for t in _windows(tr.shape[0], ctx["window"], ctx["snap_every"]):
        w = tr[t - ctx["window"]:t]
        buy = (w > 0).sum(axis=(0, 1)).astype(float)
        sell = (w < 0).sum(axis=(0, 1)).astype(float)
        n = buy + sell
        p = np.divide(buy, n, out=np.full_like(buy, 0.5), where=n > 0)
        pbar = float(np.average(p, weights=np.maximum(n, 1e-9)))
        e = np.array([np.mean(np.abs(np.random.default_rng(0).binomial(
            max(int(nn), 1), pbar, 256) / max(int(nn), 1) - pbar)) for nn in n])
        out.append(float(np.mean(np.abs(p - pbar) - e)))
    return np.asarray(out, dtype=float)


def _corr_graph_curv(ctx, kind: str) -> np.ndarray:
    R = ctx["returns"]
    cfg = CorrelationGraphConfig(window=ctx["window"], threshold=ctx["corr_threshold"])
    orc = OllivierRicciCurvature(method=ctx.get("curv_method", "lp"), alpha=ctx.get("alpha", 0.5))
    out = []
    for t in _windows(R.shape[0], ctx["window"], ctx["snap_every"]):
        W = build_correlation_graph(R[t - ctx["window"]:t], cfg)
        if not np.any(W > 0):
            out.append(0.0)
            continue
        K = orc.compute(W) if kind == "orc" else augmented_forman_ricci(W)
        v = K[np.triu_indices(W.shape[0], 1)]
        v = v[np.isfinite(v)]
        out.append(float(v.mean()) if v.size else 0.0)
    return np.asarray(out, dtype=float)


def srinivasan_signal(ctx) -> np.ndarray:
    """Ollivier-Ricci on the price-correlation graph (Srinivasan et al.)."""
    return _corr_graph_curv(ctx, "orc")


def sandhu_signal(ctx) -> np.ndarray:
    """Forman-Ricci on the price-correlation graph (Sandhu et al. 2016)."""
    return _corr_graph_curv(ctx, "forman")


def lap_csad_signal(ctx) -> np.ndarray:
    """Laplacian algebraic connectivity of the correlation graph (Huang 2023 family)."""
    R = ctx["returns"]
    cfg = CorrelationGraphConfig(window=ctx["window"], threshold=ctx["corr_threshold"])
    out = []
    for t in _windows(R.shape[0], ctx["window"], ctx["snap_every"]):
        W = build_correlation_graph(R[t - ctx["window"]:t], cfg)
        if not np.any(W > 0):
            out.append(0.0)
            continue
        L = np.diag(W.sum(axis=1)) - W
        ev = np.sort(np.linalg.eigvalsh(L))
        out.append(float(ev[1]) if ev.size > 1 else 0.0)
    return np.asarray(out, dtype=float)


def jiang_signal(ctx) -> np.ndarray:
    """Point-process style ORC on a co-activity graph over assets."""
    R = ctx["returns"]
    out = []
    for t in _windows(R.shape[0], ctx["window"], ctx["snap_every"]):
        w = R[t - ctx["window"]:t]
        thr = np.quantile(np.abs(w), 0.8)
        ev = (np.abs(w) > thr).astype(float)
        W = ev.T @ ev / max(w.shape[0], 1)
        np.fill_diagonal(W, 0.0)
        W[W < 0.05] = 0.0
        if not np.any(W > 0):
            out.append(0.0)
            continue
        K = OllivierRicciCurvature().compute(W)
        v = K[np.triu_indices(W.shape[0], 1)]
        v = v[np.isfinite(v)]
        out.append(float(v.mean()) if v.size else 0.0)
    return np.asarray(out, dtype=float)


def aa_mi_signal(ctx) -> np.ndarray:
    """Mean pairwise mutual information of the action stream.

    The critical control: it reads the SAME actions as GeomHerd, so any lead
    difference isolates the contribution of geometry rather than of the
    observation layer.
    """
    A = ctx["actions"]
    out = []
    for t in _windows(A.shape[0], ctx["window"], ctx["snap_every"]):
        w = A[t - ctx["window"]:t]
        vals = np.unique(w)
        N = w.shape[1]
        P = np.zeros((N, vals.size))
        for k, v in enumerate(vals):
            P[:, k] = (w == v).mean(axis=0)
        H = -np.nansum(np.where(P > 0, P * np.log(P + 1e-300), 0.0), axis=1)
        sub = np.arange(N) if N <= 40 else np.linspace(0, N - 1, 40).astype(int)
        mis = []
        for ii in range(len(sub)):
            for jj in range(ii + 1, len(sub)):
                i, j = sub[ii], sub[jj]
                joint = np.zeros((vals.size, vals.size))
                for a_, va in enumerate(vals):
                    ma = w[:, i] == va
                    if not ma.any():
                        continue
                    for b_, vb in enumerate(vals):
                        joint[a_, b_] = np.mean(ma & (w[:, j] == vb))
                nz = joint > 0
                Hij = -np.sum(joint[nz] * np.log(joint[nz]))
                mis.append(H[i] + H[j] - Hij)
        out.append(float(np.mean(mis)) if mis else 0.0)
    return np.asarray(out, dtype=float)


def scheffer_signal(ctx) -> np.ndarray:
    """Critical slowing down read on cross-sectional return dispersion.

    [DECISION D2] Dispersion, not the curvature signal itself: a practitioner
    monitoring for a regime change would watch dispersion, so this is the fair
    traditional-EWS control.
    """
    R = ctx["returns"]
    d = csad(R)
    out = []
    for t in _windows(d.size, ctx["window"], ctx["snap_every"]):
        w = d[t - ctx["window"]:t]
        a = lag1_autocorr(w)
        out.append(float(a) if np.isfinite(a) else 0.0)
    return np.asarray(out, dtype=float)


for _spec in [
    BaselineSpec("csad_cck", csad_cck_signal, "returns", ("returns",),
                 description="Chang-Cheng-Khorana CSAD herding regression"),
    BaselineSpec("lsv", lsv_signal, "flow", ("trades",),
                 description="Lakonishok-Shleifer-Vishny trading-flow herding"),
    BaselineSpec("srinivasan", srinivasan_signal, "price_graph", ("returns",),
                 description="Ollivier-Ricci on the price-correlation graph"),
    BaselineSpec("sandhu", sandhu_signal, "price_graph", ("returns",),
                 description="Forman-Ricci on the price-correlation graph"),
    BaselineSpec("lap_csad", lap_csad_signal, "price_graph", ("returns",),
                 description="Laplacian algebraic connectivity of the correlation graph"),
    BaselineSpec("jiang", jiang_signal, "price_graph", ("returns",),
                 description="Point-process Ollivier-Ricci on co-activity"),
    BaselineSpec("aa_mi", aa_mi_signal, "action", ("actions",), reads_actions=True,
                 description="Action-agreement mutual information (same-substrate control)"),
    BaselineSpec("scheffer", scheffer_signal, "csd", ("returns",),
                 description="Critical slowing down on cross-sectional dispersion"),
]:
    register(_spec)

