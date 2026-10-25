
"""WO-8 -- is the agent graph carrying geometry, or one number wearing nine hats?

**The hypothesis.** `geomherd/substrates/cws.py` couples every noise trader to
the population mean:

    m = kappa * sigma.mean(axis=0) + h + idiosyncratic noise

There is no adjacency matrix anywhere in the substrate. Agents are
*exchangeable*: conditional on the common field path their action processes are
i.i.d. across agents. The windowed agreement matrix is then an exchangeable
array whose entries concentrate on a single scalar -- the collision probability
q(t) of the common action marginal -- and after sparsification the snapshot
graph is conditionally Erdos-Renyi G(N, q(t)).

Every functional of G(N, q) concentrates on a deterministic function of q.
Density, largest-component fraction, component count, dyad shares and mean
Ollivier-Ricci curvature are then reparametrisations of the same scalar, and no
amount of optimal transport can recover information the graph does not contain.
The prediction is sharp and falsifiable:

    Delta AUROC(curvature - density) -> 0 as N grows,
    and curvature is conditionally independent of the label given density.

If that is what is happening it explains the whole WO-4..WO-7 pattern at once:
A7's +0.013/+0.036 flipping to -0.019 when the baseline window moved, A14's 0/4
at two separate runways, M-7's dyad guard becoming a no-op at largest-component
0.997, and beta_minus turning out to be a sparsity statistic at R^2 = 0.75
against density. Seven disappointments become one measurement -- and the
measurement says what to change.

## The primary statistic, and why it is not the obvious one

The obvious test is to residualise the channel on density and score the
residual. It does not work, and the failure is instructive enough to belong in
the paper:

* **Nonlinearity.** Curvature is a smooth nonlinear function of density. A
  linear fit on the baseline window extrapolates badly into the high-density
  region and the extrapolation error is itself monotone in density, so the
  residual recovers the density signal. On synthetic data generated to satisfy
  exchangeability exactly, the linear-residual test returns AUROC 1.00.
* **The maximum.** Any trajectory-level statistic built as a peak over a
  residual turns a variance difference into an AUROC difference. Supercritical
  runs spend longer where the control fit is coarsest and so win on residual
  spread alone. A nonparametric residual still returns 0.87 under exact
  exchangeability.

What does work is a conditional test with a refinement diagnostic. Stratify all
pre-event snapshots into density bins, compute AUROC of the channel against the
label *within* each bin, pool by stratum weight, then repeat over a ladder of
bin counts:

    reparametrisation      -> conditional AUROC DECREASES toward 0.5 as bins refine
    conditional information -> conditional AUROC INCREASES and stabilises above it

The direction of the refinement curve is the verdict, which is what makes the
test robust to the bin-width choice that usually sinks stratified comparisons.
Validated on synthetic data: exchangeable 0.581 -> 0.506, a +0.010 conditional
offset 0.621 -> 0.948, a +0.05 offset 0.757 -> 1.000.

## What is deliberately not claimed here

The Erdos-Renyi null (`er_null_curve`) is built on binary-weight graphs because
the cache does not persist the edge-weight distribution. A near-zero
`kappa_excess` is therefore strong evidence for exchangeability; a non-zero
excess is NOT yet evidence of structure, since weight heterogeneity alone can
produce it. Closing that needs two new cached signals (`edge_weight_mean`,
`edge_weight_cv`) -- GOLDEN_GUIDE section 5, WO-9.

Read-only. Nothing here simulates, rebuilds or writes to the cache.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


#: The bin ladder. Powers of two so refinement is visibly geometric; stopping at
#: 128 because below ~20 points a stratum stops estimating anything.
DEFAULT_BINS = (4, 8, 16, 32, 64, 128)
#: A conditional AUROC inside this band is not evidence of extra information.
CHANCE_BAND = 0.55
#: Strata smaller than this are dropped rather than estimated.
MIN_STRATUM = 20


# ================================================================ pure maths

# --- section: controls ---

from .conditional import *  # noqa: F401,F403


# ------------------------------------------------- secondary: residualisation
def _ols(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    x, y = x[m], y[m]
    if float(x.std()) < 1e-12:
        return float(y.mean()), 0.0, 0.0
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - A @ coef) ** 2).sum()) / ss_tot if ss_tot > 1e-30 else 0.0
    return float(coef[0]), float(coef[1]), float(r2)


def fit_control_coeffs(Y, D, fit_w: int, mode: str = "per_trajectory") -> dict:
    """Fit ``Y ~ a + b*D`` on the first `fit_w` columns only. Causal, label-free.

    Reported for its R^2, which describes how much of the channel density
    already explains. Do NOT read the residual's AUROC as evidence: see the
    module docstring for the two ways that misleads.
    """
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    D = np.atleast_2d(np.asarray(D, dtype=float))
    n, T = Y.shape
    w = int(max(1, min(fit_w, T)))
    if mode == "pooled":
        a, b, r2 = _ols(D[:, :w].ravel(), Y[:, :w].ravel())
        return {"a": np.full(n, a), "b": np.full(n, b), "r2": np.full(n, r2),
                "mode": mode, "fit_w": w}
    A = np.empty(n); B = np.empty(n); R = np.empty(n)
    for i in range(n):
        A[i], B[i], R[i] = _ols(D[i, :w], Y[i, :w])
    return {"a": A, "b": B, "r2": R, "mode": mode, "fit_w": w}


def residualise(Y, D, fit_w: int, mode: str = "per_trajectory"):
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    D = np.atleast_2d(np.asarray(D, dtype=float))
    co = fit_control_coeffs(Y, D, fit_w, mode)
    R = Y - (co["a"][:, None] + co["b"][:, None] * D)
    bad = ~np.isfinite(co["a"]) | ~np.isfinite(co["b"])
    if bad.any():
        R[bad] = np.nan
    return R, co


# ------------------------------------------------------------- collinearity
def _rank(v):
    out = np.full(v.shape, np.nan)
    m = np.isfinite(v)
    if m.sum() < 2:
        return out
    x = v[m]
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size, dtype=float)
    r[order] = np.arange(1, x.size + 1, dtype=float)
    xs = x[order]
    i = 0
    while i < xs.size:
        j = i
        while j + 1 < xs.size and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    out[m] = r
    return out


def _pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    x, y = a[m], b[m]
    sx, sy = float(x.std()), float(y.std())
    if sx < 1e-12 or sy < 1e-12:
        return float("nan")
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))


def within_trajectory_spearman(X, Y, upto: int | None = None) -> np.ndarray:
    """Per-trajectory Spearman. Pooling would answer a different question."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    if upto:
        X, Y = X[:, :upto], Y[:, :upto]
    out = np.full(X.shape[0], np.nan)
    for i in range(X.shape[0]):
        out[i] = _pearson(_rank(X[i]), _rank(Y[i]))
    return out


def collinearity_matrix(series: dict, upto: int | None = None) -> pd.DataFrame:
    names = list(series)
    M = pd.DataFrame(np.eye(len(names)), index=names, columns=names, dtype=float)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = within_trajectory_spearman(series[a], series[b], upto)
            v = float(np.nanmedian(np.abs(r))) if np.isfinite(r).any() else np.nan
            M.loc[a, b] = M.loc[b, a] = v
    return M


def effective_rank(C) -> float:
    """Participation ratio of the eigenvalues: how many statistics are really here.

    1.0 means every column is the same statistic under a monotone relabelling.
    A control family with effective rank near 1 turns "loses to five free
    statistics" into "ties with one", which is a materially different sentence.
    """
    A = np.asarray(C, dtype=float)
    A = np.nan_to_num(A, nan=0.0)
    A = 0.5 * (A + A.T)
    ev = np.clip(np.linalg.eigvalsh(A), 0.0, None)
    s = float(ev.sum())
    if s <= 0:
        return float("nan")
    p = ev / s
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


# --------------------------------------------------------------- ER null
def er_null_curve(n_nodes: int, qs, orc_fn, n_samples: int = 3,
                  seed: int = 0) -> pd.DataFrame:
    """kappa_ER(q): mean Ollivier-Ricci curvature of G(n, q), by edge density.

    `orc_fn(W) -> (n, n)` is injected so the caller picks the backend and this
    stays testable without the geometry package. In the repo:

        from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
        er_null_curve(66, np.linspace(0.02, 0.98, 25),
                      OllivierRicciCurvature(alpha=0.5).compute)

    Binary weights. See the module docstring for what that licenses.
    """
    rng = np.random.default_rng(seed)
    n = int(n_nodes)
    iu = np.triu_indices(n, 1)
    rows = []
    for q in np.asarray(qs, dtype=float):
        vals = []
        for _ in range(int(max(1, n_samples))):
            W = np.zeros((n, n))
            e = rng.random(iu[0].size) < q
            W[iu[0][e], iu[1][e]] = 1.0
            W = W + W.T
            K = np.asarray(orc_fn(W), dtype=float)
            k = K[iu][e]
            k = k[np.isfinite(k)]
            if k.size:
                vals.append(float(k.mean()))
        rows.append({"q": float(q),
                     "kappa_er_mean": float(np.mean(vals)) if vals else float("nan"),
                     "kappa_er_sd": float(np.std(vals)) if len(vals) > 1 else 0.0,
                     "n_samples": len(vals)})
    return pd.DataFrame(rows)


def kappa_excess(kappa_obs, density_obs, curve: pd.DataFrame) -> np.ndarray:
    """Observed curvature minus what an unstructured graph of that density gives."""
    q = np.asarray(curve["q"], dtype=float)
    k = np.asarray(curve["kappa_er_mean"], dtype=float)
    ok = np.isfinite(q) & np.isfinite(k)
    obs = np.asarray(kappa_obs, dtype=float)
    if ok.sum() < 2:
        return np.full_like(obs, np.nan)
    order = np.argsort(q[ok])
    pred = np.interp(np.asarray(density_obs, dtype=float),
                     q[ok][order], k[ok][order], left=np.nan, right=np.nan)
    return obs - pred


# ==================================================== repo-facing wrappers




