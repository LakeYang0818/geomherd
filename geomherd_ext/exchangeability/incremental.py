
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

# --- section: incremental ---

from .reports import *  # noqa: F401,F403
from .reports import _ols, _pearson, _rank  # noqa: F401


# ------------------------------------- WO-8b: joint controls and uncertainty
def _logistic_fit(X, y, ridge: float = 1e-3, iters: int = 40):
    """Ridge-regularised logistic regression by Newton steps. No sklearn.

    Ridge is not tuning, it is what keeps the Hessian invertible when two
    controls are rank-identical -- which on this cache four of them are.
    """
    X = np.asarray(X, dtype=float)
    X = np.hstack([np.ones((X.shape[0], 1)), X])
    y = np.asarray(y, dtype=float)
    b = np.zeros(X.shape[1])
    for _ in range(int(iters)):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
        w = np.clip(p * (1 - p), 1e-6, None)
        g = X.T @ (y - p) - ridge * b
        H = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def _logistic_score(X, b):
    X = np.hstack([np.ones((np.asarray(X).shape[0], 1)), np.asarray(X, dtype=float)])
    return X @ b


def incremental_auroc(channel, label, controls, mask=None, n_folds: int = 5,
                      seed: int = 0, standardise: bool = True,
                      basis: str = "spline", n_knots: int = 8) -> dict:
    """Out-of-fold AUROC of (controls + channel) minus (controls alone).

    **Why this and not a product-grid stratification.** Conditioning on several
    controls by binning each one and taking the product grid is the obvious
    generalisation of the refinement curve, and it does not work: when the
    controls are correlated the grid is mostly empty, the surviving cells are
    label-unbalanced, and the estimate is unstable. Tested on synthetic data
    where the answers are known, the product grid called a channel explained by
    density alone "real extra information" (separation 0.092) and a genuinely
    conditional channel "explained" (0.043). Both backwards. It was removed
    rather than tuned.

    Incremental out-of-fold AUROC has none of those problems: it handles
    correlated controls natively, needs no cells, and answers the question the
    reader actually asks -- does adding this channel to everything the graph
    gives away for free improve the held-out separation?

    Folds are blocked by TRAJECTORY. Snapshots inside a run are heavily
    dependent, so a snapshot-level split would leak a trajectory across the fold
    boundary and inflate every number in the table.
    """
    K = np.atleast_2d(np.asarray(channel, dtype=float))
    y = np.asarray(label).astype(int)
    C = [np.atleast_2d(np.asarray(c, dtype=float)) for c in controls]
    n, T = K.shape
    keep = np.isfinite(K)
    for c in C:
        keep &= np.isfinite(c)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)

    traj = np.repeat(np.arange(n)[:, None], T, axis=1)[keep]
    L = np.repeat(y[:, None], T, axis=1)[keep]
    Xc = expand_controls(np.column_stack([c[keep] for c in C]), basis, n_knots)
    xk = K[keep][:, None]
    if standardise:
        def z(A):
            m, s_ = A.mean(axis=0), A.std(axis=0)
            s_ = np.where(s_ < 1e-12, 1.0, s_)
            return (A - m) / s_
        Xc, xk = z(Xc), z(xk)
    Xf = np.hstack([Xc, xk])

    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    fold_of_traj = np.zeros(n, dtype=int)
    fold_of_traj[order] = np.arange(n) % int(n_folds)
    fold = fold_of_traj[traj]

    s_ctrl = np.full(L.size, np.nan)
    s_full = np.full(L.size, np.nan)
    per_fold = []
    for f in range(int(n_folds)):
        te = fold == f
        tr = ~te
        if te.sum() < 20 or len(np.unique(L[tr])) < 2 or len(np.unique(L[te])) < 2:
            continue
        bc = _logistic_fit(Xc[tr], L[tr])
        bf = _logistic_fit(Xf[tr], L[tr])
        s_ctrl[te] = _logistic_score(Xc[te], bc)
        s_full[te] = _logistic_score(Xf[te], bf)
        per_fold.append({
            "fold": f,
            "auroc_controls": auroc_np(s_ctrl[te], L[te]),
            "auroc_with_channel": auroc_np(s_full[te], L[te]),
            "n_test": int(te.sum()),
        })
    df = pd.DataFrame(per_fold)
    if len(df):
        df["delta"] = df["auroc_with_channel"] - df["auroc_controls"]
    ok = np.isfinite(s_ctrl) & np.isfinite(s_full)
    a_c = auroc_np(s_ctrl[ok], L[ok]) if ok.sum() > 2 else float("nan")
    a_f = auroc_np(s_full[ok], L[ok]) if ok.sum() > 2 else float("nan")
    d = df["delta"] if len(df) else pd.Series(dtype=float)
    out = {
        "auroc_controls": float(a_c),
        "auroc_with_channel": float(a_f),
        "delta_auroc": float(a_f - a_c),
        "delta_fold_mean": float(d.mean()) if len(d) else float("nan"),
        "delta_fold_sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
        "delta_fold_sign_consistency": float((d > 0).mean()) if len(d) else float("nan"),
        # Fold-level t: the mean increment against its own spread across folds.
        # On synthetic data this reads 5.7 for a real increment and below 0.4 for
        # a channel fully explained by the controls -- a clean order of magnitude,
        # which matters because the increment itself is ceiling-limited whenever
        # the controls already sit near 0.97.
        "delta_t": (float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
                    if len(d) > 1 and float(d.std(ddof=1)) > 0 else float("nan")),
        "n_folds_used": int(len(df)),
        "n_points": int(ok.sum()),
        "per_fold": df,
    }
    # No permutation null here, and the reason is a bug worth recording.
    # Permuting the channel across trajectories leaves the pre-event mask behind:
    # row i keeps ITS OWN mask, which ends at its own tau*, while the values now
    # come from another run. Event rows therefore contribute early snapshots and
    # non-event rows late ones, so the time trend of any channel becomes
    # label-correlated and the "null" outscores the real thing. Measured on
    # synthetic data with a known answer, it returned z = -2.8 to -6.4 for every
    # case including pure noise. Inference here is fold-level, and the optional
    # trajectory bootstrap below resamples channel, controls, label and mask
    # together so nothing can come apart.
    return out


def bootstrap_separation(channel, label, control, n_bins: int, mask=None,
                         n_boot: int = 400, seed: int = 0,
                         min_stratum: int = MIN_STRATUM,
                         controls=None) -> dict:
    """Trajectory-level bootstrap CI on |AUROC - 0.5|.

    Resampling TRAJECTORIES, not snapshots: snapshots within a run are heavily
    dependent, so a snapshot bootstrap would report an interval several times
    too tight and would make a separation of 0.05 look decisive.

    A point estimate that clears a pre-registered band by 0.002 is not a result
    until this interval exists. It is the difference between "conditional" and
    "on the threshold".
    """
    rng = np.random.default_rng(seed)
    K = np.atleast_2d(np.asarray(channel, dtype=float))
    y = np.asarray(label).astype(int)
    n = K.shape[0]
    ctrls = ([np.atleast_2d(np.asarray(c, dtype=float)) for c in controls]
             if controls else [np.atleast_2d(np.asarray(control, dtype=float))])
    # [CHANGED] The multi-control branch below calls `stratified_auroc_multi`,
    # which exists nowhere in the repository: it went out with the product-grid
    # stratification that `incremental_auroc`'s docstring records as removed
    # rather than tuned, and the call site was left behind. Reaching it raised
    # NameError several frames into a loop. Failing here instead says what to do,
    # and refusing rather than reimplementing the grid is deliberate, since the
    # grid was removed for returning answers that were measurably backwards.
    if len(ctrls) > 1:
        raise NotImplementedError(
            "bootstrap_separation has no multi-control path. "
            "stratified_auroc_multi was removed with the product-grid "
            "stratification and no replacement was written. Pass a single "
            "control, or use incremental_auroc, which conditions on correlated "
            "controls natively and is what the WO-8b verdict rests on.")
    M = np.asarray(mask, dtype=bool) if mask is not None else None

    def one(idx):
        cs = [c[idx] for c in ctrls]
        mm = M[idx] if M is not None else None
        if len(cs) == 1:
            r = stratified_auroc(K[idx], y[idx], cs[0], n_bins, mm, min_stratum)
        else:
            r = stratified_auroc_multi(K[idx], y[idx], cs, n_bins, mm, min_stratum)
        return r["auroc"]

    obs = one(np.arange(n))
    vals = []
    for _ in range(int(n_boot)):
        v = one(rng.integers(0, n, size=n))
        if np.isfinite(v):
            vals.append(abs(v - 0.5))
    if not vals:
        return {"separation": abs(obs - 0.5) if np.isfinite(obs) else np.nan,
                "lo": np.nan, "hi": np.nan, "n_boot": 0}
    v = np.asarray(vals)
    return {"separation": abs(obs - 0.5) if np.isfinite(obs) else float("nan"),
            "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
            "median": float(np.median(v)), "n_boot": int(v.size)}


def collinear_blocks(M: pd.DataFrame, threshold: float = 0.95) -> list:
    """Group controls that are the same statistic under a monotone relabelling.

    The scalar effective rank is a blunt instrument: on the WO-8 run it returned
    1.542 against a 1.5 cutoff and printed the wrong sentence, while the matrix
    itself said something unambiguous -- four of the five controls sit at
    |rho| = 1.000 with each other. Blocks report what the scalar rounds away.
    """
    names = list(M.columns)
    seen, blocks = set(), []
    for a in names:
        if a in seen:
            continue
        grp = [a]
        seen.add(a)
        for b in names:
            if b in seen:
                continue
            if all(float(M.loc[b, g]) >= threshold for g in grp):
                grp.append(b)
                seen.add(b)
        blocks.append(grp)
    return blocks

# ================================== WO-8c: calibrated nulls and flexible controls
def hinge_basis(x: np.ndarray, n_knots: int = 8) -> np.ndarray:
    """Piecewise-linear spline basis on quantile knots, plus a square term.

    Deliberately not a smoothing spline: hinge functions on quantile knots are
    stable, need no extra dependency, and cannot blow up outside the observed
    range, which matters because the channel and the control are read over the
    same support.
    """
    x = np.asarray(x, dtype=float).ravel()
    cols = [x, x ** 2]
    if n_knots > 0:
        ks = np.quantile(x[np.isfinite(x)], np.linspace(0, 1, n_knots + 2)[1:-1])
        for k in np.unique(ks):
            cols.append(np.maximum(0.0, x - k))
    return np.column_stack(cols)


def expand_controls(Xc: np.ndarray, basis: str = "linear", n_knots: int = 8,
                    interactions: bool = True) -> np.ndarray:
    """Give the control model at least as much flexibility as the channel has.

    **Why this exists.** A logistic model that is LINEAR in density cannot
    represent a smooth monotone function of density. Curvature is exactly such a
    function. So a channel can raise held-out AUROC purely by handing the model a
    nonlinear basis in a control it already has -- no new information, a real
    increment. On synthetic data where the channel is a deterministic function of
    density, a linear control model reports delta = +0.0088 at t = 12; the same
    test with an expanded basis reports +0.0002.

    Any incremental-AUROC claim made against a linear control model is therefore
    uninterpretable when the channel is a smooth transform of the controls, which
    on this substrate it is.
    """
    Xc = np.atleast_2d(np.asarray(Xc, dtype=float))
    if basis == "linear":
        out = Xc
    elif basis in ("spline", "poly"):
        nk = n_knots if basis == "spline" else 0
        out = np.hstack([hinge_basis(Xc[:, j], nk) for j in range(Xc.shape[1])])
    else:
        raise ValueError(f"unknown basis {basis!r}")
    if interactions and Xc.shape[1] > 1:
        pr = [Xc[:, i] * Xc[:, j]
              for i in range(Xc.shape[1]) for j in range(i + 1, Xc.shape[1])]
        out = np.hstack([out, np.column_stack(pr)])
    return out


def calibrated_null_channel(channel, control, mask=None, n_bins: int = 64,
                            seed: int = 0) -> np.ndarray:
    """A channel with the same relationship to the control but NO extra information.

    Built by replacing each value with another value drawn from the SAME control
    stratum. The marginal, the control relationship and the noise scale all
    survive; every scrap of conditional information is destroyed by construction,
    so the true conditional AUROC is exactly 0.5.

    Running the refinement ladder on this is how the ladder gets a null band. It
    is the only way to tell a curve that rises because confounding is being
    removed from one that rises because strata are thinning: at 512 bins on this
    cache only 250 of 512 strata survive the minimum-size filter and the pooled
    pair weight has fallen 3.5-fold from its value at 64.
    """
    rng = np.random.default_rng(seed)
    K = np.atleast_2d(np.asarray(channel, dtype=float)).copy()
    C = np.atleast_2d(np.asarray(control, dtype=float))
    keep = np.isfinite(K) & np.isfinite(C)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    c = C[keep]
    if c.size < 2:
        return K
    e = np.quantile(c, np.linspace(0.0, 1.0, int(n_bins) + 1))
    e[-1] = np.nextafter(e[-1], np.inf)
    b = np.clip(np.digitize(c, e[1:-1]), 0, int(n_bins) - 1)
    v = K[keep].copy()
    out = v.copy()
    for k in np.unique(b):
        idx = np.flatnonzero(b == k)
        if idx.size > 1:
            out[idx] = v[rng.permutation(idx)]
    K[keep] = out
    return K


def null_band(channel, label, control, mask=None, bins=DEFAULT_BINS,
              n_draws: int = 20, seed: int = 0, shuffle_bins: int = 64,
              min_stratum: int = MIN_STRATUM) -> pd.DataFrame:
    """The ladder's own null band: what separation a no-information channel shows.

    Read every real curve against this, rung by rung. A rung where the real
    separation sits inside the band has measured nothing at that resolution,
    however far from 0.5 it looks.
    """
    rows = []
    for d in range(int(n_draws)):
        Kn = calibrated_null_channel(channel, control, mask, shuffle_bins, seed + d)
        cur = refinement_curve(Kn, label, control, mask, bins, min_stratum)
        for _, r in cur.iterrows():
            rows.append({"draw": d, "n_bins": int(r["n_bins"]),
                         "separation": abs(float(r["auroc"]) - 0.5)
                         if np.isfinite(r["auroc"]) else np.nan})
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    return (df.groupby("n_bins")["separation"]
            .agg(null_median="median", null_p95=lambda v: np.nanpercentile(v, 95),
                 null_max="max", n_draws="count").reset_index())

# ============================ WO-8d: the pre-event mask is a collider
def time_matched_mask(tau_star, n_snapshots: int, baseline_w: int = 0,
                      seed: int = 0) -> np.ndarray:
    """`pre_event_mask` with the label-dependent time support removed.

    **The bug this closes, which was mine.** `pre_event_mask` keeps snapshots in
    [baseline_w, tau*). For a trajectory with an event that is a short early
    window; for one without, it is the whole run. On this cache that means 419
    event trajectories contribute about 13 snapshots each and 381 non-event
    trajectories contribute 48, so **77% of all points come from non-event runs
    and the two classes occupy different ranges of the snapshot index**.

    The mask is defined by the outcome, so conditioning on being in the sample
    already encodes the label. Any channel with a time trend then separates the
    classes through selection alone, with no information about the label at all.
    Measured on synthetic data built exactly that way, a channel equal to
    f(density) plus a pure time trend produced

        controls = [density]                  delta = +0.235, t = 16.2
        controls = [density, snapshot index]  delta = -0.00003, t = -1.4

    and the snapshot index alone lifted the control model from AUROC 0.645 to
    0.893. That is a collider, not a covariate.

    This function gives every trajectory a window drawn from the SAME
    distribution: trajectories with an event keep [baseline_w, tau*); the rest
    are assigned a pseudo-tau* resampled from the observed tau* values. The index
    distribution then matches across classes by construction, and most of the
    data survives -- unlike a common-window restriction, which on this cache
    would cut to the shortest event window and discard three quarters of it.

    Use it INSTEAD of `pre_event_mask` for any incremental or conditional test,
    and control for the snapshot index as well when you want belt and braces.
    """
    tau = np.asarray(tau_star, dtype=int)
    rng = np.random.default_rng(seed)
    observed = tau[tau > int(baseline_w)]
    if observed.size == 0:
        return pre_event_mask(tau, n_snapshots, baseline_w)
    end = np.where(tau >= 0, tau, rng.choice(observed, size=tau.size, replace=True))
    end = np.clip(end, int(baseline_w) + 1, int(n_snapshots))
    t = np.arange(int(n_snapshots))[None, :]
    return (t >= int(baseline_w)) & (t < end[:, None])


def snapshot_index_control(shape) -> np.ndarray:
    """The snapshot index as an (n, T) control, for the belt-and-braces version."""
    n, T = shape
    return np.repeat(np.arange(T, dtype=float)[None, :], n, axis=0)


def mask_audit(mask, label) -> dict:
    """Is the sample's time support label-dependent? Read before trusting any delta."""
    m = np.asarray(mask, dtype=bool)
    y = np.asarray(label).astype(int)
    T = m.shape[1]
    t = np.repeat(np.arange(T)[None, :], m.shape[0], axis=0)
    pos, neg = m & (y[:, None] == 1), m & (y[:, None] == 0)
    out = {"n_points": int(m.sum()),
           "share_from_negative": float(neg.sum() / m.sum()) if m.sum() else np.nan,
           "mean_index_positive": float(t[pos].mean()) if pos.any() else np.nan,
           "mean_index_negative": float(t[neg].mean()) if neg.any() else np.nan,
           "points_per_positive_trajectory": float(pos.sum(axis=1)[y == 1].mean())
           if (y == 1).any() else np.nan,
           "points_per_negative_trajectory": float(neg.sum(axis=1)[y == 0].mean())
           if (y == 0).any() else np.nan}
    out["index_gap"] = out["mean_index_negative"] - out["mean_index_positive"]
    return out




