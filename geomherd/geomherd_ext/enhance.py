
"""Two signal upgrades that need no rebuild: density control, and fusion.

**Density control.** Graph density beats curvature on discrimination (0.974 vs
0.894) and the manuscript answers with prose. The proper answer is a
degree-preserving rewiring null, which needs the snapshot graphs and therefore a
rebuild. This module gives the cheap version that runs on the cached scalars
today: fit the calm-pool relationship kappa ~ a + b*density, then use the
**residual** as the signal. If curvature carries structure that density does not
explain, the residual still discriminates; if it does not, we learn that now
rather than after a multi-hour re-run.

The fit is causal and label-free: coefficients come from the pre-baseline
window only, where by construction no event has occurred, and the reported
number is fitted on a held-out block of seeds.

**Fusion.** The paper monitors one channel at a time. Cohesion (kappa+),
bridge depth (kappa-) and flow (tau_sing) are different physical mechanisms
observed on the same geometry, and a detector that watches one is discarding
the other two. Rank fusion is the default because it has **no fitted
parameters at all** — nothing to overfit, nothing to disclose, no held-out set
required. A logistic fusion is offered for comparison, but it is scored
out-of-fold only, by seed block, and the in-fold number is never returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from geomherd.statistics import auroc, auroc_with_bootstrap_ci

from . import detect
from .adapter import Slate

__all__ = ["DensityLaw", "fit_density_law", "residualise", "add_residuals",
           "logistic_irls", "delta_auc_over_density", "rank_fuse", "add_fused",
           "seed_blocks", "fusion_report"]


# =========================================================== density control
@dataclass(frozen=True)
class DensityLaw:
    a: float
    b: float
    r2: float
    n_points: int
    quadratic: float = 0.0

    def predict(self, d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, dtype=float)
        return self.a + self.b * d + self.quadratic * d * d


def fit_density_law(sl: Slate, signal: str, baseline_w: int = 35,
                    density: str = "density", rows: np.ndarray | None = None,
                    quadratic: bool = False) -> DensityLaw:
    """Least squares of `signal` on `density` over PRE-BASELINE snapshots only.

    Using only ``t < baseline_w`` is what makes this causal: at that point no
    trajectory has reached tau*, so the fitted law describes the calm relation
    between agreement volume and curvature rather than the cascade.
    """
    if signal not in sl.scores or density not in sl.scores:
        raise KeyError(f"need both {signal!r} and {density!r} in the slate")
    idx = np.arange(sl.n) if rows is None else np.asarray(rows)
    y = sl.scores[signal][idx, :baseline_w].ravel()
    d = sl.scores[density][idx, :baseline_w].ravel()
    m = np.isfinite(y) & np.isfinite(d)
    y, d = y[m], d[m]
    if y.size < 8:
        return DensityLaw(0.0, 0.0, 0.0, int(y.size))
    cols = [np.ones_like(d), d] + ([d * d] if quadratic else [])
    A = np.vstack(cols).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return DensityLaw(float(coef[0]), float(coef[1]), r2, int(y.size),
                      float(coef[2]) if quadratic else 0.0)


def residualise(sl: Slate, signal: str, law: DensityLaw,
                density: str = "density") -> np.ndarray:
    """`signal` minus what the calm density law predicts. Same (n, T) shape."""
    return sl.scores[signal] - law.predict(sl.scores[density])


def add_residuals(sl: Slate, signals=("kappa_pos_mean", "kappa_pos_mass",
                                      "beta_minus", "kappa_bar"),
                  baseline_w: int = 35, density: str = "density",
                  rows: np.ndarray | None = None) -> dict:
    """Add `<signal>_resid` channels in place; return the fitted laws."""
    laws = {}
    for s in signals:
        if s not in sl.scores or density not in sl.scores:
            continue
        law = fit_density_law(sl, s, baseline_w, density, rows)
        sl.scores[f"{s}_resid"] = residualise(sl, s, law, density)
        laws[s] = law
    return laws


# ------------------------------------------------------------ nested delta-AUC
def logistic_irls(X: np.ndarray, y: np.ndarray, n_iter: int = 50,
                  ridge: float = 1.0, center=None, scale=None) -> np.ndarray:
    """Tiny ridge-stabilised IRLS logistic. No sklearn dependency.

    Two details that matter here rather than in a textbook. **Standardisation**:
    the GLR peak and the density peak differ by orders of magnitude, and an
    unscaled design makes the Hessian numerically singular. **A real ridge**:
    when a curvature channel separates the classes almost perfectly the
    unpenalised MLE diverges, the fitted coefficients run away, and the
    out-of-fold predictions of the LARGER model come out worse than the smaller
    one -- which would read as "curvature hurts" when it is only "the optimiser
    blew up". The penalty is applied on the standardised scale and never to the
    intercept, so it is a mild prior rather than a thumb on the scale.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if center is None:
        center = X.mean(axis=0)
    if scale is None:
        scale = X.std(axis=0)
    scale = np.where(np.asarray(scale) > 1e-12, scale, 1.0)
    X = (X - center) / scale
    X = np.hstack([np.ones((X.shape[0], 1)), X])
    pen = np.eye(X.shape[1]) * ridge
    pen[0, 0] = 0.0                      # never penalise the intercept
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        eta = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-9, None)
        z = eta + (y - p) / w
        WX = X * w[:, None]
        H = X.T @ WX + pen
        try:
            new = np.linalg.solve(H, X.T @ (w * z))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(new)) or np.max(np.abs(new - beta)) < 1e-8:
            beta = new if np.all(np.isfinite(new)) else beta
            break
        beta = new
    return beta


def seed_blocks(sl: Slate, n_folds: int = 5) -> list[np.ndarray]:
    """Fold assignment by SEED, so no trajectory shares a seed across folds.

    The resampling unit throughout this project is the seed, not the snapshot
    and not the trajectory; anything else understates the correlation between
    trajectories generated from the same stream.
    """
    seeds = sl.seeds if sl.seeds is not None else np.arange(sl.n)
    uniq = np.unique(seeds)
    order = np.argsort(uniq)
    folds = [[] for _ in range(n_folds)]
    for i, s in enumerate(uniq[order]):
        folds[i % n_folds].append(s)
    return [np.isin(seeds, f) for f in folds]


def delta_auc_over_density(sl: Slate, cfg: detect.AlarmConfig,
                           signal: str = "kappa_pos_mean",
                           density: str = "density", label: str = "event",
                           n_folds: int = 5) -> dict:
    """Out-of-fold AUROC of {density} vs {density + curvature}.

    This is the third leg of the density criterion, and the one that answers
    the objection in the form a reviewer will pose it: *given* density, does
    curvature add anything? Scored strictly out-of-fold by seed block, so the
    increment cannot be manufactured by fitting.
    """
    y = sl.label(label).astype(int)
    d = detect.peak_statistic(sl.scores[density], cfg)
    k = detect.peak_statistic(sl.scores[signal], cfg)
    finite = np.isfinite(d) & np.isfinite(k)
    p_base = np.full(sl.n, np.nan)
    p_full = np.full(sl.n, np.nan)
    for test in seed_blocks(sl, n_folds):
        tr = (~test) & finite
        te = test & finite
        if tr.sum() < 10 or te.sum() < 2 or len(np.unique(y[tr])) < 2:
            continue
        Xb_tr, Xb_te = d[tr, None], d[te, None]
        Xf_tr = np.column_stack([d[tr], k[tr]])
        Xf_te = np.column_stack([d[te], k[te]])
        for Xtr, Xte, dest in ((Xb_tr, Xb_te, p_base), (Xf_tr, Xf_te, p_full)):
            c, sc = Xtr.mean(axis=0), Xtr.std(axis=0)
            sc = np.where(sc > 1e-12, sc, 1.0)
            beta = logistic_irls(Xtr, y[tr], center=c, scale=sc)
            Z = np.hstack([np.ones((int(te.sum()), 1)), (Xte - c) / sc])
            dest[te] = Z @ beta
    ok = np.isfinite(p_base) & np.isfinite(p_full)
    a_b = auroc(p_base[ok], y[ok])
    a_f = auroc(p_full[ok], y[ok])
    return {"signal": signal, "density": density, "n_scored": int(ok.sum()),
            "auroc_density_only": a_b, "auroc_density_plus_curvature": a_f,
            "delta_auc": a_f - a_b,
            "curvature_earns_its_place": bool(np.isfinite(a_f - a_b) and (a_f - a_b) > 0.0),
            "note": "out-of-fold by seed block; no in-fold number is returned"}


# ==================================================================== fusion
def _rank(v: np.ndarray) -> np.ndarray:
    """Average ranks in [0, 1]; NaNs get the midpoint so they neither help nor hurt."""
    v = np.asarray(v, dtype=float)
    out = np.full(v.size, 0.5)
    m = np.isfinite(v)
    if m.sum() < 2:
        return out
    x = v[m]
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size, dtype=float)
    i = 0
    xs = x[order]
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    out[m] = r / max(x.size - 1, 1)
    return out


def rank_fuse(sl: Slate, channels, cfg: detect.AlarmConfig,
              weights=None) -> np.ndarray:
    """Per-trajectory fused score: the mean normalised rank across channels.

    Rank fusion has **no fitted parameters**, so there is nothing to overfit and
    nothing to hold out. It is also scale-free, which matters because kappa+,
    beta- and tau_sing live on incomparable scales. Weights, if given, are
    pre-registered constants — never fitted to the label.
    """
    chans = [c for c in channels if c in sl.scores]
    if not chans:
        return np.full(sl.n, np.nan)
    w = np.ones(len(chans)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    R = np.zeros(sl.n)
    for wi, c in zip(w, chans):
        R += wi * _rank(detect.peak_statistic(sl.scores[c], cfg))
    return R


def add_fused(sl: Slate, channels, cfg: detect.AlarmConfig,
              name: str = "geomherd_fused") -> list[str]:
    """Add a fused *series* (not just a score) so it can enter the frontier.

    A fused peak score would give a discrimination number but no alarm time, and
    an alarm time is the whole point. So the fusion is applied per snapshot: each
    channel is standardised against its own pre-baseline window and the channels
    are averaged, giving a series the same detector can run on.
    """
    chans = [c for c in channels if c in sl.scores]
    if not chans:
        return []
    Z = None
    for c in chans:
        X = sl.scores[c]
        zz = np.vstack([detect.baseline_z(row, cfg.baseline_w) for row in X])
        Z = zz if Z is None else Z + zz
    sl.scores[name] = Z / len(chans)
    sl.raw[name] = sl.scores[name]
    return chans


def fusion_report(sl: Slate, cfg: detect.AlarmConfig, candidates: dict,
                  label: str = "event", n_boot: int = 2000) -> pd.DataFrame:
    """Score every candidate channel set; the winner must beat its own parts.

    A fusion that does not beat its best single channel is not a contribution,
    it is a complication — so the single channels are scored in the same table.
    """
    y = sl.label(label).astype(int)
    rows = []
    for name, chans in candidates.items():
        present = [c for c in chans if c in sl.scores]
        if not present:
            continue
        s = rank_fuse(sl, present, cfg)
        r = auroc_with_bootstrap_ci(s, y, n_boot=n_boot)
        rows.append({"combination": name, "n_channels": len(present),
                     "channels": ", ".join(present),
                     "auroc": r["auroc"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1]})
    return pd.DataFrame(rows).sort_values("auroc", ascending=False)


