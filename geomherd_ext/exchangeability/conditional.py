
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

# --- section: conditional ---


def auroc_np(score, label) -> float:
    """Rank AUROC with ties handled, NaN-safe, no sklearn dependency."""
    s = np.asarray(score, dtype=float).ravel()
    l = np.asarray(label).ravel()
    m = np.isfinite(s)
    s, l = s[m], l[m]
    pos, neg = s[l == 1], s[l == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    x = np.concatenate([pos, neg])
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    r = np.empty(x.size, dtype=float)
    r[order] = np.arange(1, x.size + 1, dtype=float)
    i = 0
    while i < xs.size:
        j = i
        while j + 1 < xs.size and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0)
                 / (pos.size * neg.size))


def pre_event_mask(tau_star, n_snapshots: int, baseline_w: int = 0) -> np.ndarray:
    """(n, T) bool: snapshots at or after the baseline and strictly before tau*.

    Post-event snapshots separate the classes trivially and would turn a
    conditional-independence test into a description of the aftermath.
    """
    tau = np.asarray(tau_star, dtype=int)
    t = np.arange(int(n_snapshots))[None, :]
    end = np.where(tau >= 0, tau, int(n_snapshots))[:, None]
    return (t >= int(baseline_w)) & (t < end)


def stratified_auroc(channel, label, control, n_bins: int, mask=None,
                     min_stratum: int = MIN_STRATUM) -> dict:
    """AUROC of `channel` against `label` within bins of `control`, pooled.

    `label` is per trajectory and is broadcast across that trajectory's
    snapshots. Strata are weighted by their discordant-pair count, so a stratum
    contributes in proportion to the information it actually carries.
    """
    K = np.atleast_2d(np.asarray(channel, dtype=float))
    C = np.atleast_2d(np.asarray(control, dtype=float))
    y = np.asarray(label).astype(int)
    if K.shape != C.shape:
        raise ValueError(f"shape mismatch {K.shape} vs {C.shape}")
    L = np.repeat(y[:, None], K.shape[1], axis=1)
    keep = np.isfinite(K) & np.isfinite(C)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    s, c, l = K[keep], C[keep], L[keep]
    nb = int(n_bins)
    if s.size < min_stratum * 2:
        return {"n_bins": nb, "auroc": float("nan"), "n_used": int(s.size),
                "n_strata": 0, "pair_weight": 0.0}
    edges = np.quantile(c, np.linspace(0.0, 1.0, nb + 1))
    edges[-1] = np.nextafter(edges[-1], np.inf)
    b = np.clip(np.digitize(c, edges[1:-1]), 0, nb - 1)
    num = den = 0.0
    used = 0
    for k in range(nb):
        mk = b == k
        if mk.sum() < min_stratum:
            continue
        a = auroc_np(s[mk], l[mk])
        w = float((l[mk] == 1).sum()) * float((l[mk] == 0).sum())
        if np.isfinite(a) and w > 0:
            num += a * w
            den += w
            used += 1
    return {"n_bins": nb, "auroc": (num / den) if den > 0 else float("nan"),
            "n_used": int(s.size), "n_strata": used, "pair_weight": float(den)}


def refinement_curve(channel, label, control, mask=None, bins=DEFAULT_BINS,
                     min_stratum: int = MIN_STRATUM) -> pd.DataFrame:
    """Conditional AUROC as a function of stratification fineness.

    The shape is the test. A channel that is a monotone relabelling of the
    control has a curve that falls to chance; a channel with genuine conditional
    information has one that rises and settles.
    """
    return pd.DataFrame([stratified_auroc(channel, label, control, nb, mask,
                                          min_stratum) for nb in bins])


def curve_verdict(curve: pd.DataFrame, band: float = CHANCE_BAND) -> dict:
    """REPARAMETRISATION / CONDITIONAL / UNDETERMINED, from the curve's endpoint.

    Read on the SEPARATION |AUROC - 0.5|, not on AUROC itself. Because
    AUROC(-x) = 1 - AUROC(x) exactly, a channel that is strongly anti-aligned
    with the label at matched control is exactly as informative as one that is
    aligned, and only the declared direction differs. Working on the separation
    means the direction never has to be chosen by taking a maximum, so there is
    no selection to price.

    The endpoint decides; the slope only says whether it has settled. A curve
    still falling at the finest estimable resolution has not converged and is
    reported as UNDETERMINED rather than resolved in either direction.
    """
    ok = curve[np.isfinite(curve["auroc"]) & (curve["n_strata"] > 0)]
    if len(ok) < 2:
        return {"verdict": "UNDETERMINED",
                "reason": "fewer than two usable bin settings",
                "coarse": float("nan"), "fine": float("nan"),
                "separation": float("nan"), "slope": float("nan"),
                "direction": "?", "n_settings": int(len(ok)),
                "finest_bins": float("nan")}
    coarse = float(ok["auroc"].iloc[0])
    fine = float(ok["auroc"].iloc[-1])
    sep = abs(fine - 0.5)
    sep_coarse = abs(coarse - 0.5)
    slope = sep - sep_coarse
    margin = float(band) - 0.5
    if sep <= margin:
        v = "REPARAMETRISATION"
        why = ("conditional separation is inside the chance band at the finest "
               "estimable resolution: at matched control the channel does not "
               "distinguish the classes, so its unconditional signal is the "
               "control's signal in different units")
    elif slope >= 0:
        v = "CONDITIONAL"
        why = ("conditional separation holds and does not shrink under "
               "refinement: the channel separates the label at matched control")
    else:
        v = "UNDETERMINED"
        why = ("outside the band but still shrinking under refinement; extend "
               "the bin ladder before reading it as information")
    return {"verdict": v, "reason": why, "coarse": coarse, "fine": fine,
            "separation": sep, "slope": slope,
            "direction": "+" if fine >= 0.5 else "-",
            "n_settings": int(len(ok)), "finest_bins": int(ok["n_bins"].iloc[-1])}


def permutation_null(channel, label, control, n_bins: int, mask=None,
                     n_perm: int = 200, seed: int = 0,
                     min_stratum: int = MIN_STRATUM) -> dict:
    """Label-permuted null for the stratified statistic, at one bin setting.

    Whole trajectories are permuted, not snapshots, so within-run dependence
    stays intact and the null is not artificially tight.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(label).astype(int)
    obs = stratified_auroc(channel, y, control, n_bins, mask, min_stratum)["auroc"]
    vals = []
    for _ in range(int(n_perm)):
        v = stratified_auroc(channel, rng.permutation(y), control, n_bins,
                             mask, min_stratum)["auroc"]
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"observed": obs, "null_mean": np.nan, "null_sd": np.nan,
                "z": np.nan, "p_two_sided": np.nan, "n_perm": 0}
    v = np.asarray(vals)
    sd = float(v.std())
    p = float((np.abs(v - v.mean()) >= abs(obs - v.mean())).mean()) \
        if np.isfinite(obs) else float("nan")
    return {"observed": float(obs), "null_mean": float(v.mean()), "null_sd": sd,
            "z": float((obs - v.mean()) / sd) if sd > 0 else float("nan"),
            "p_two_sided": p, "n_perm": int(v.size)}






