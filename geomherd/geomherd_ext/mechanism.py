
"""Where a signal's alarm direction comes from, when the declaration is wrong.

The WO-4 run found every negative-curvature channel far below chance:
`kappa_neg_mass` 0.044, `beta_minus` 0.053, `kappa_neg_mean` 0.208. Flipped they
are 0.956, 0.947 and 0.792 -- among the strongest channels in the study.

**Flipping them because they score better flipped is exactly the label-touching
tuning the project forbids.** An AUROC below chance is not evidence about
direction; it is the same evidence read twice. So this module derives direction
from a statistic that never sees a label:

    signal ~ a + b * density,  fitted on PRE-BASELINE snapshots only

Two things make this admissible. It is **causal**: the pre-baseline window
precedes tau* on every trajectory by construction, so no post-event value enters
the fit. And it is **label-free**: the fit does not know which trajectories
coordinate, so its coefficient cannot be steered by the outcome. Permuting every
label leaves it bit-identical, which the smoke suite asserts.

**The assumption, stated plainly.** The bridge is "coordination on this
substrate looks like densification of the agreement graph". That is a claim
about the substrate, not a theorem, and it is what carries the sign from b to a
direction. It is defensible here -- density is the strongest single predictor in
the study (AUROC 0.841) -- but it is an assumption, so this module reports and
never silently applies. `--apply-mechanism-orientation` exists, is off by
default, and is a disclosed methodological change when used.

**Two statistics, not one.** A pooled slope can be produced by a handful of
trajectories. The per-trajectory sign consistency says whether the relationship
holds *within* runs. A channel whose pooled slope and within-trajectory sign
disagree has not earned a re-declaration on this evidence.

On the WO-4 cache the answer is not marginal: beta_minus falls with density at
R2 = 0.751, fitted before any event, on no labels. beta_minus is a **sparsity**
statistic -- as the graph densifies, a smaller share of its edges are bridges.
Declaring it "higher is more alarming" declared the physics backwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from geomherd.evaluation.orientation import HIGHER_IS_ALARM, is_declared
from geomherd.statistics import auroc

from . import detect
from .adapter import Slate

__all__ = ["MechanismVerdict", "mechanism_table", "mechanism_orientation",
           "apply_mechanism_orientation", "MIN_R2", "MIN_SIGN_CONSISTENCY"]

#: Below this the pooled slope is noise and the mechanism declines to speak.
MIN_R2 = 0.10
#: Share of trajectories whose within-run slope must share the pooled sign.
MIN_SIGN_CONSISTENCY = 0.70


@dataclass(frozen=True)
class MechanismVerdict:
    signal: str
    declared_higher_is_alarm: bool
    slope: float
    r2: float
    sign_consistency: float
    n_points: int
    determined: bool
    implied_higher_is_alarm: bool | None
    agrees: bool | None

    @property
    def verdict(self) -> str:
        if not self.determined:
            return "UNDETERMINED"
        return "AGREES" if self.agrees else "CONTRADICTS"


def _pooled_slope(y: np.ndarray, d: np.ndarray) -> tuple[float, float, int]:
    m = np.isfinite(y) & np.isfinite(d)
    y, d = y[m], d[m]
    if y.size < 8 or float(d.std()) < 1e-12:
        return float("nan"), 0.0, int(y.size)
    A = np.vstack([np.ones_like(d), d]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else 0.0
    return float(coef[1]), float(r2), int(y.size)


def _sign_consistency(Y: np.ndarray, D: np.ndarray, pooled: float) -> float:
    """Share of trajectories whose own pre-baseline slope matches the pooled sign."""
    if not np.isfinite(pooled) or pooled == 0.0:
        return float("nan")
    signs = []
    for y, d in zip(Y, D):
        m = np.isfinite(y) & np.isfinite(d)
        if m.sum() < 4 or float(d[m].std()) < 1e-12:
            continue
        b = float(np.polyfit(d[m], y[m], 1)[0])
        if np.isfinite(b) and b != 0.0:
            signs.append(np.sign(b) == np.sign(pooled))
    return float(np.mean(signs)) if signs else float("nan")


def mechanism_orientation(sl: Slate, signal: str, baseline_w: int,
                          control: str = "density",
                          min_r2: float = MIN_R2,
                          min_sign_consistency: float = MIN_SIGN_CONSISTENCY
                          ) -> MechanismVerdict:
    """Direction implied by the calm-pool relationship with `control`.

    Fitted on the RAW series, never the oriented one: orienting first would fold
    the declaration being tested into its own test.
    """
    declared = bool(HIGHER_IS_ALARM.get(signal, True))
    if signal not in sl.raw or control not in sl.raw:
        return MechanismVerdict(signal, declared, float("nan"), 0.0, float("nan"),
                                0, False, None, None)
    Y = sl.raw[signal][:, :baseline_w]
    D = sl.raw[control][:, :baseline_w]
    slope, r2, n = _pooled_slope(Y.ravel(), D.ravel())
    cons = _sign_consistency(Y, D, slope)
    determined = bool(np.isfinite(slope) and slope != 0.0 and r2 >= min_r2
                      and np.isfinite(cons) and cons >= min_sign_consistency)
    implied = bool(slope > 0) if determined else None
    return MechanismVerdict(signal, declared, slope, r2, cons, n, determined,
                            implied, None if implied is None else implied == declared)


def mechanism_table(sl: Slate, cfg: detect.AlarmConfig, label: str = "event",
                    control: str = "density", signals=None) -> pd.DataFrame:
    """Declared direction against the mechanism, with both AUROCs beside them.

    The AUROC columns are reported so the disagreement is visible, and are
    deliberately NOT what decides the verdict -- `verdict` is a function of the
    label-free columns only.
    """
    y = sl.label(label).astype(int)
    names = sorted(signals or sl.raw)
    rows = []
    for nm in names:
        if nm == control or not np.isfinite(sl.raw[nm]).any():
            continue
        v = mechanism_orientation(sl, nm, cfg.baseline_w, control)
        as_decl = auroc(detect.peak_statistic(sl.scores[nm], cfg), y)
        rows.append({
            "signal": nm,
            "declared_higher_is_alarm": v.declared_higher_is_alarm,
            "orientation_declared": is_declared(nm),
            "calm_slope_vs_density": v.slope,
            "calm_r2": v.r2,
            "within_trajectory_sign_consistency": v.sign_consistency,
            "mechanism_implies_higher_is_alarm": v.implied_higher_is_alarm,
            "verdict": v.verdict,
            "auroc_as_declared": as_decl,
            "auroc_flipped": (1.0 - as_decl) if np.isfinite(as_decl) else np.nan,
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["verdict", "auroc_as_declared"])
        df.attrs["contradicted"] = list(df.loc[df["verdict"] == "CONTRADICTS", "signal"])
        df.attrs["undetermined"] = list(df.loc[df["verdict"] == "UNDETERMINED", "signal"])
        df.attrs["control"] = control
    return df


def apply_mechanism_orientation(sl: Slate, table: pd.DataFrame) -> list[str]:
    """Re-orient the contradicted channels IN PLACE. A disclosed change, not a fix.

    Returns the names it flipped. `sl.raw` is untouched, so every audit can still
    be recomputed against the series as stored. Use only behind an explicit flag
    and report the list in the paper alongside the mechanism table that justified
    it -- the justification is the calm-pool coefficient, never the AUROC.
    """
    flipped = []
    for _, r in table.iterrows():
        if r["verdict"] != "CONTRADICTS":
            continue
        nm = str(r["signal"])
        sl.scores[nm] = -np.asarray(sl.scores[nm], dtype=float)
        flipped.append(nm)
    return flipped


