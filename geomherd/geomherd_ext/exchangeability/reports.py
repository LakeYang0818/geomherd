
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

# --- section: reports ---

from .controls import *  # noqa: F401,F403
from .controls import _ols, _pearson, _rank  # noqa: F401


def channel_report(sl, cfg, channels, control: str = "density",
                   label: str = "event", bins=DEFAULT_BINS,
                   n_perm: int = 0, seed: int = 0) -> pd.DataFrame:
    """One row per channel: is it information, or the control relabelled?

    Uses `sl.raw`, not `sl.scores`: the conditional test is run on the series as
    stored and the implied direction is read off the result, so a declared
    orientation cannot fold itself into its own test.
    """
    if control not in sl.raw:
        return pd.DataFrame()
    y = sl.label(label).astype(int)
    D = sl.raw[control]
    mask = pre_event_mask(sl.tau_star, D.shape[1], getattr(cfg, "baseline_w", 0))
    bw = int(getattr(cfg, "baseline_w", 8))

    rows = []
    for c in channels:
        if c not in sl.raw or c == control:
            continue
        Y = sl.raw[c]
        if not np.isfinite(Y).any() or float(np.nanstd(Y)) < 1e-15:
            continue
        # One direction only: AUROC(-x) = 1 - AUROC(x), so the mirrored curve
        # carries no extra information and taking a maximum over the two would
        # invent a selection that has to be priced.
        cur = refinement_curve(Y, y, D, mask, bins)
        v = curve_verdict(cur)
        co = fit_control_coeffs(Y, D, bw)
        rho = within_trajectory_spearman(Y, D, bw)
        row = {
            "channel": c,
            "direction": v["direction"],
            "cond_auroc_coarse": v["coarse"],
            "cond_auroc_fine": v["fine"],
            "separation_fine": v["separation"],
            "refinement_slope": v["slope"],
            "verdict": v["verdict"],
            "finest_bins": v["finest_bins"],
            "control_r2_median": float(np.nanmedian(co["r2"])),
            "abs_rho_control_median": float(np.nanmedian(np.abs(rho))),
        }
        if n_perm:
            est = cur[np.isfinite(cur["auroc"]) & (cur["n_strata"] > 0)]
            nb = int(est["n_bins"].iloc[-1]) if len(est) else int(bins[0])
            p = permutation_null(Y, y, D, nb, mask, n_perm=n_perm, seed=seed)
            row.update({"perm_bins": nb, "perm_z": p["z"], "perm_p": p["p_two_sided"]})
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        # A channel with no conditional information is not automatically a
        # relabelling of the control: pure noise lands in the same place. The
        # control fit separates the two, and only one of them is a finding.
        df["class"] = np.where(
            df["verdict"] != "REPARAMETRISATION", df["verdict"],
            np.where(df["control_r2_median"] >= 0.50,
                     "REPARAMETRISATION_OF_CONTROL", "UNINFORMATIVE"))
        df = df.sort_values(["verdict", "separation_fine"], ascending=[True, False])
    return df


def control_collinearity(sl, families=("struct",), extra=(),
                         upto: int | None = None) -> dict:
    """How many distinct statistics the control families actually contain."""
    from .. import select
    names = []
    for fam in families:
        names += [s for s in select.CONTROL_FAMILIES.get(fam, ()) if s in sl.raw]
    names += [s for s in extra if s in sl.raw and s not in names]
    live = [s for s in names
            if np.isfinite(sl.raw[s]).any() and float(np.nanstd(sl.raw[s])) > 1e-15]
    dead = [s for s in names if s not in live]
    if len(live) < 2:
        return {"matrix": pd.DataFrame(), "effective_rank": float("nan"),
                "live": live, "degenerate": dead, "n_live": len(live)}
    M = collinearity_matrix({s: sl.raw[s] for s in live}, upto)
    return {"matrix": M, "effective_rank": effective_rank(M),
            "live": live, "degenerate": dead, "n_live": len(live)}





