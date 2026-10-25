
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
from geomherd.geometry.components import component_labels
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


def _corr_window(R: np.ndarray, t: int, window: int, threshold: float):
    """(W, C) for one window: thresholded |corr| weights and the signed corr."""
    X = np.asarray(R[t - window:t], dtype=float)
    cfg = CorrelationGraphConfig(window=window, threshold=threshold)
    W = build_correlation_graph(X, cfg)
    if X.shape[0] < 3 or X.shape[1] < 2:
        return W, np.zeros_like(W)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    C = np.nan_to_num(np.corrcoef((X - X.mean(axis=0)) / sd, rowvar=False), nan=0.0)
    return W, C


def orc_corr_mean_signal(ctx) -> np.ndarray:
    """LEGACY "srinivasan": mean Ollivier-Ricci on the correlation graph, d = w.

    Kept under an honest name so the submitted Table 2/3 rows can be reproduced.
    It has no Ricci flow and no surgery, so it is not Srinivasan's method.
    """
    return _corr_graph_curv(ctx, "orc")


def samal_forman_signal(ctx) -> np.ndarray:
    """LEGACY "sandhu": mean augmented Forman-Ricci on the correlation graph.

    Forman curvature on a stock correlation network is the comparison of Samal
    et al. (2021); Sandhu et al. (2016) used Ollivier-Ricci. Kept under an
    honest name so the submitted rows can be reproduced.
    """
    return _corr_graph_curv(ctx, "forman")


def sandhu_signal(ctx) -> np.ndarray:
    """Ollivier-Ricci on the correlation graph with the correlation DISTANCE.

    [REBUTTAL FIX] Sandhu, Georgiou & Tannenbaum (2016) read Ollivier-Ricci
    curvature off a correlation network. Here the lazy-walk measures use the
    |correlation| weights and the ground metric uses the standard correlation
    distance d_ij = sqrt(2 (1 - rho_ij)), so the curvature is computed in a
    genuine metric. Check the construction against the original before the
    camera-ready; what matters for the comparison is that it is Ollivier on a
    metric, not Forman on similarities.
    """
    R = ctx["returns"]
    orc = OllivierRicciCurvature(method=ctx.get("curv_method", "lp"),
                                 alpha=ctx.get("alpha", 0.5), metric="custom")
    out = []
    for t in _windows(R.shape[0], ctx["window"], ctx["snap_every"]):
        W, C = _corr_window(R, t, ctx["window"], ctx["corr_threshold"])
        if not np.any(W > 0):
            out.append(0.0)
            continue
        L = np.sqrt(np.clip(2.0 * (1.0 - C), 1e-12, None))
        K = orc.compute(W, L=L)
        v = K[np.triu_indices(W.shape[0], 1)]
        v = v[np.isfinite(v)]
        out.append(float(v.mean()) if v.size else 0.0)
    return np.asarray(out, dtype=float)


def srinivasan_signal(ctx, n_iter: int = 10, eps: float = 0.1) -> np.ndarray:
    """Ricci flow with surgery on the correlation graph (Srinivasan-style).

    [REBUTTAL FIX] The submitted "srinivasan" was a plain curvature mean. This
    runs a normalised discrete Ricci flow on the correlation-distance lengths
    (lengths of negatively curved edges stretch), cuts edges stretched beyond
    mean + 1 sd, and reports the share of assets in the largest surviving
    component: a market moving as one block keeps it at 1. Follows the
    community-detection flow of Ni et al. (2019); confirm the statistic against
    Srinivasan (2026) before calling it a reproduction.
    """
    R = ctx["returns"]
    orc = OllivierRicciCurvature(method=ctx.get("curv_method", "lp"),
                                 alpha=ctx.get("alpha", 0.5), metric="custom")
    out = []
    for t in _windows(R.shape[0], ctx["window"], ctx["snap_every"]):
        W, C = _corr_window(R, t, ctx["window"], ctx["corr_threshold"])
        n = W.shape[0]
        if not np.any(W > 0):
            out.append(1.0 / max(n, 1))
            continue
        L = np.where(W > 0, np.sqrt(np.clip(2.0 * (1.0 - C), 1e-12, None)), 0.0)
        for _ in range(n_iter):
            K = np.nan_to_num(orc.compute(W, L=L), nan=0.0)
            Ln = np.where(W > 0, L * (1.0 - eps * K), 0.0)
            Ln = np.clip(Ln, 1e-9, None) * (W > 0)
            m_old, m_new = L[W > 0].mean(), Ln[W > 0].mean()
            L = Ln * (m_old / m_new) if m_new > 0 else Ln
        e = L[W > 0]
        cut = e.mean() + e.std()
        kept = np.where((W > 0) & (L <= cut), W, 0.0)
        lab = component_labels(kept)
        out.append(float(np.bincount(lab).max() / n) if lab.size else 0.0)
    return np.asarray(out, dtype=float)


def lap_csad_signal(ctx) -> np.ndarray:
    """Laplacian-energy-like measure LEL = sum_k sqrt(mu_k) (Huang et al. 2023).

    [REBUTTAL FIX] The submitted "lap_csad" was the algebraic connectivity
    (second Laplacian eigenvalue), which is not the LEL measure Huang et al.
    add to the CSAD regression. That statistic is kept as `alg_connectivity`.
    """
    R = ctx["returns"]
    cfg = CorrelationGraphConfig(window=ctx["window"], threshold=ctx["corr_threshold"])
    out = []
    for t in _windows(R.shape[0], ctx["window"], ctx["snap_every"]):
        W = build_correlation_graph(R[t - ctx["window"]:t], cfg)
        L = np.diag(W.sum(axis=1)) - W
        ev = np.clip(np.linalg.eigvalsh(L), 0.0, None)
        out.append(float(np.sqrt(ev).sum()))
    return np.asarray(out, dtype=float)


def alg_connectivity_signal(ctx) -> np.ndarray:
    """LEGACY "lap_csad": Laplacian algebraic connectivity of the correlation graph."""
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
    """PROXY for Jiang et al. (2023): ORC on a co-exceedance graph over assets.

    Jiang et al. build their network from a multivariate Hawkes process; this
    uses co-occurrence of large absolute returns instead. Report it as a proxy.
    """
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
                 description="Ricci flow with surgery on the correlation graph"),
    BaselineSpec("sandhu", sandhu_signal, "price_graph", ("returns",),
                 description="Ollivier-Ricci on the correlation-distance graph"),
    BaselineSpec("lap_csad", lap_csad_signal, "price_graph", ("returns",),
                 description="Laplacian-energy-like measure of the correlation graph"),
    BaselineSpec("jiang", jiang_signal, "price_graph", ("returns",),
                 description="Co-exceedance Ollivier-Ricci (proxy for Jiang et al.)"),
    BaselineSpec("orc_corr_mean", orc_corr_mean_signal, "price_graph", ("returns",),
                 description="LEGACY submitted 'srinivasan': ORC mean, d = w"),
    BaselineSpec("samal_forman", samal_forman_signal, "price_graph", ("returns",),
                 description="LEGACY submitted 'sandhu': Forman mean"),
    BaselineSpec("alg_connectivity", alg_connectivity_signal, "price_graph", ("returns",),
                 description="LEGACY submitted 'lap_csad': algebraic connectivity"),
    BaselineSpec("aa_mi", aa_mi_signal, "action", ("actions",), reads_actions=True,
                 description="Action-agreement mutual information (same-substrate control)"),
    BaselineSpec("scheffer", scheffer_signal, "csd", ("returns",),
                 description="Critical slowing down on cross-sectional dispersion"),
]:
    register(_spec)



