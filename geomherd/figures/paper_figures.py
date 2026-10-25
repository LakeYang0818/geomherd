
"""Figure builders, one per claim, each a pure function of a CSV path.

Every builder takes paths and an output stem, reads nothing else, and writes a
provenance sidecar naming what it read. Nothing here touches the trace cache, so
the whole set rebuilds in seconds and no figure can quietly outlive its numbers.

The figures are named for the claim rather than for their position in a
document, because position changes at every resubmission and the claim does not.

No in-figure text is set below the 9 pt floor that `style.use` establishes. A
label small enough to need shrinking is a sign the panel is carrying too many
series, and the fix is to split the panel, which is why the mechanism and
incremental figures are two panels rather than one crowded one.

    from geomherd.figures import paper_figures as pf
    pf.fig_frontier("results/wo6/frontier.csv", "figures/fig_frontier")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geomherd.evaluation.slate import family_of
from geomherd.figures import style as gfs

__all__ = ["fig_frontier", "fig_lead_is_event_time", "fig_mechanism_reversal",
           "fig_incremental", "fig_refinement", "fig_ablation"]

_FAMILY_LABEL = {
    "geometry": "curvature (ours)",
    "structural": "free structural",
    "price_graph": "price graph",
    "comparator": "other comparator",
    "control": "control",
}


def _short(name: str) -> str:
    """Variant and channel names as they should read on an axis.

    The `A05_` prefixes order the rows in a CSV and carry nothing on a tick
    label, and an underscore renders as a word break nobody intends.
    """
    s = str(name)
    if len(s) > 4 and s[0] == "A" and s[1:3].isdigit() and s[3] == "_":
        s = s[4:]
    return s.replace("_", " ")


def _best_per_family(df: pd.DataFrame, value_col: str,
                     families=("geometry", "structural", "price_graph")) -> pd.DataFrame:
    """Per budget, the best-performing signal within each family.

    Best is computed here rather than read from a precomputed dominance table so
    that the family map has exactly one definition in the codebase.
    """
    d = df.copy()
    d["family"] = d["signal"].map(family_of)
    d = d[d["family"].isin(families)]
    idx = d.groupby(["family", "budget"])[value_col].idxmax()
    return d.loc[idx].sort_values(["family", "budget"])


# --------------------------------------------------------------------- frontier
def fig_frontier(frontier_csv, out_stem, *, families=("geometry", "structural",
                                                      "price_graph")) -> dict:
    """Censored lead and recall against a matched false-alarm budget.

    The two panels belong together. Read alone, the delay panel says the method
    is competitive; read with the recall panel it says the win against the price
    family is coverage, and that the free structural family is ahead on both.
    Splitting them is how a coverage result gets read as a timing result.
    """
    df = pd.read_csv(frontier_csv)
    best = _best_per_family(df, "censored_mean_lead_steps", families)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=gfs.DOUBLE)
    for fam in families:
        sub = best[best["family"] == fam].sort_values("budget")
        if sub.empty:
            continue
        role = gfs.role_for(fam)
        lbl = _FAMILY_LABEL.get(fam, fam)
        ax1.plot(sub["budget"], sub["censored_mean_lead_steps"],
                 color=gfs.PALETTE[role], linestyle=gfs.LINESTYLES[role],
                 marker=gfs.MARKERS[role], markersize=4.0, label=lbl)
        rec = df.merge(sub[["family", "budget", "signal"]],
                       on=["budget", "signal"], how="inner").sort_values("budget")
        ax2.plot(rec["budget"], rec["recall"],
                 color=gfs.PALETTE[role], linestyle=gfs.LINESTYLES[role],
                 marker=gfs.MARKERS[role], markersize=4.0, label=lbl)

    ax1.set_xlabel("false-alarm budget")
    ax1.set_ylabel("censored mean lead (steps)")
    ax1.set_title("(a) lead at matched budget", loc="left")
    ax1.grid(axis="y")
    ax2.set_xlabel("false-alarm budget")
    ax2.set_ylabel("recall")
    ax2.set_title("(b) coverage at the same budget", loc="left")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    res = gfs.save(fig, out_stem, source=frontier_csv,
                   note="best signal per family at each budget; family map from "
                        "geomherd.evaluation.slate.family_of")
    plt.close(fig)
    return res


# ------------------------------------------------------- lead is the event time
def fig_lead_is_event_time(per_trajectory_csv, out_stem, *,
                           signals=("kappa_bar", "density")) -> dict:
    """Lead against event time, with the arithmetic ceiling drawn on.

    A detector that fires at the earliest eligible snapshot has a lead of
    `event_t - dead_time` by construction, which is the diagonal. Points sitting
    on the diagonal mean the lead distribution is the event-time distribution.
    The two correlations printed on each panel are the compact version of the
    same statement.
    """
    df = pd.read_csv(per_trajectory_csv)
    dead = float(np.nanmin(df["alarm_t"].to_numpy(dtype=float)))

    fig, axes = plt.subplots(1, len(signals), figsize=gfs.DOUBLE, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sig in zip(axes, signals):
        d = df[(df["signal"] == sig) & df["has_event"].astype(bool)
               & df["fired"].astype(bool)].copy()
        d = d[np.isfinite(d["alarm_t"].to_numpy(dtype=float))]
        at = d["alarm_t"].to_numpy(dtype=float)
        et = d["event_t"].to_numpy(dtype=float)
        lead = et - at
        role = gfs.role_for(family_of(sig))
        # Opaque markers. Any alpha blends the series colour towards white and
        # the blended tone lands under the 4.5:1 contrast floor, which the
        # compliance audit catches. Overplotting is acceptable here because the
        # message is the position of the cloud against the ceiling line, not
        # the density within it.
        ax.scatter(et, lead, s=5, alpha=1.0, color=gfs.PALETTE[role],
                   marker=gfs.MARKERS[role], linewidths=0)
        xs = np.linspace(dead, float(np.nanmax(et)), 50)
        ax.plot(xs, xs - dead, color=gfs.PALETTE["reference"], linewidth=1.0,
                label=f"ceiling (fire at t={dead:.0f})")
        ax.axhline(0.0, color=gfs.PALETTE["chance"], linewidth=0.8,
                   linestyle=(0, (1, 1)))
        ce = float(np.corrcoef(lead, et)[0, 1]) if lead.size > 2 else float("nan")
        ca = float(np.corrcoef(lead, at)[0, 1]) if lead.size > 2 else float("nan")
        ax.set_title(f"{sig}\n$r$(lead, event)$=${ce:.2f}, "
                     f"$r$(lead, alarm)$=${ca:.2f}", loc="left")
        ax.set_xlabel(r"event time $\tau^{\star}$ (steps)")
        ax.grid(axis="y")
    axes[0].set_ylabel("lead (steps)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    res = gfs.save(fig, out_stem, source=per_trajectory_csv,
                   note=f"dead_time inferred from the panel as {dead:.0f} steps")
    plt.close(fig)
    return res


# ------------------------------------------------------------ mechanism reversal
def fig_mechanism_reversal(mechanism_csv, out_stem) -> dict:
    """Calm-pool slope against density and the within-trajectory sign consistency.

    The fit is label-free and pre-baseline, so this is the figure that licenses
    the re-declaration. Channels are ordered by slope, which puts the bridge
    fraction alone on the negative side and makes the reading visible without
    the caption. The consistency panel is what separates a re-declaration from a
    coin flip: a slope with consistency near 0.5 is noise however large it is.
    """
    df = pd.read_csv(mechanism_csv)
    d = df[df["verdict"].isin(["AGREES", "CONTRADICTS"])].copy()
    d = d[~d["signal"].astype(str).str.endswith("_guarded")]
    d = d.sort_values("calm_slope_vs_density").reset_index(drop=True)

    y = np.arange(len(d))
    contradicts = (d["verdict"] == "CONTRADICTS").to_numpy()
    colors = [gfs.PALETTE["baseline"] if c else gfs.PALETTE["ours"] for c in contradicts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=gfs.DOUBLE, sharey=True)
    b1 = ax1.barh(y, d["calm_slope_vs_density"], color=colors, height=0.62)
    for b, c in zip(b1, contradicts):
        if c:
            b.set_hatch("//")
    ax1.axvline(0.0, color=gfs.PALETTE["reference"], linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([_short(s) for s in d["signal"]])
    ax1.set_xlabel("slope against density (calm pool)")
    ax1.set_title("(a) mechanism fit", loc="left")
    ax1.grid(axis="x")

    b2 = ax2.barh(y, d["within_trajectory_sign_consistency"], color=colors,
                  height=0.62)
    for b, c in zip(b2, contradicts):
        if c:
            b.set_hatch("//")
    ax2.axvline(0.5, color=gfs.PALETTE["chance"], linewidth=0.8,
                linestyle=(0, (1, 1)))
    ax2.set_xlim(0.0, 1.05)
    ax2.set_xlabel("within-trajectory sign consistency")
    ax2.set_title("(b) stability of the sign", loc="left")
    ax2.grid(axis="x")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=gfs.PALETTE["baseline"],
                             hatch="//", label="contradicts declared"),
               plt.Rectangle((0, 0), 1, 1, facecolor=gfs.PALETTE["ours"],
                             label="agrees")]
    ax2.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    res = gfs.save(fig, out_stem, source=mechanism_csv,
                   note="hatched bars are channels whose measured direction "
                        "contradicts the direction previously declared")
    plt.close(fig)
    return res


# ------------------------------------------------------------- incremental value
def fig_incremental(incremental_csv, out_stem, *, null_csv=None,
                    separation_csv=None) -> dict:
    """Out-of-fold AUROC added by each channel over the free structural family.

    The scale is the point. The increments sit in the third decimal, and drawing
    them beside a calibrated null is what separates "small and real" from
    "small". Sign consistency across folds is folded into the tick label rather
    than printed as a second annotation, so the axis stays at the 9 pt floor.
    """
    inc = pd.read_csv(incremental_csv).sort_values("delta")
    has_right = separation_csv is not None and Path(separation_csv).exists()

    fig, axes = plt.subplots(1, 2 if has_right else 1,
                             figsize=gfs.DOUBLE if has_right else gfs.SINGLE_TALL)
    axes = np.atleast_1d(axes)
    ax = axes[0]

    y = np.arange(len(inc))
    adds = inc["adds"].astype(bool).to_numpy()
    colors = [gfs.PALETTE["ours"] if a else gfs.PALETTE["control"] for a in adds]
    bars = ax.barh(y, inc["delta"], color=colors, height=0.62)
    for b, a in zip(bars, adds):
        if not a:
            b.set_hatch("..")
    ax.axvline(0.0, color=gfs.PALETTE["reference"], linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{_short(c)} ({s:.1f})"
                        for c, s in zip(inc["channel"], inc["sign_consistency"])])
    ax.set_xlabel(r"$\Delta$AUROC over the free family")
    ax.set_title("(a) incremental value, out of fold", loc="left")
    ax.grid(axis="x")

    if has_right:
        sep = pd.read_csv(separation_csv).sort_values("separation")
        ax2 = axes[1]
        yy = np.arange(len(sep))
        lo = (sep["separation"] - sep["lo"]).to_numpy(dtype=float)
        hi = (sep["hi"] - sep["separation"]).to_numpy(dtype=float)
        if null_csv is not None and Path(null_csv).exists():
            nul = pd.read_csv(null_csv)
            fine = nul.sort_values("n_bins").groupby("channel").tail(1)
            band = float(np.nanmax(fine["null_p95"].to_numpy(dtype=float)))
            ax2.axvspan(0, band, color=gfs.PALETTE["grid"], zorder=0,
                        label=r"null $p_{95}$")
        ax2.errorbar(sep["separation"], yy, xerr=np.vstack([lo, hi]), fmt="o",
                     markersize=4.0, color=gfs.PALETTE["ours"],
                     ecolor=gfs.PALETTE["ours"], elinewidth=1.0, capsize=2,
                     zorder=3)
        ax2.set_yticks(yy)
        ax2.set_yticklabels([_short(c) for c in sep["channel"]])
        ax2.set_xlabel("conditional separation")
        ax2.set_title("(b) against a calibrated null", loc="left")
        ax2.grid(axis="x")
        ax2.legend(loc="lower right")

    fig.tight_layout()
    srcs = [incremental_csv] + [p for p in (separation_csv, null_csv)
                                if p is not None and Path(p).exists()]
    res = gfs.save(fig, out_stem, source=srcs,
                   note="tick labels carry sign consistency across folds in "
                        "parentheses; hatched bars were not kept by selection")
    plt.close(fig)
    return res


# ---------------------------------------------------------------- refinement
def fig_refinement(curve_dir, out_stem, *, channels=None, max_channels: int = 6) -> dict:
    """AUROC against conditioning resolution, one line per channel.

    Conditioning on the free family at increasing resolution is the test the
    negative result rests on. A channel whose curve stays flat near chance as the
    strata refine is carrying nothing the counts do not already have. The panel
    is capped at a handful of channels, ranked by distance from chance at the
    finest stratification, because a legend that needs eight entries needs a
    table instead.
    """
    paths = sorted(Path(curve_dir).glob("curve_*.csv"))
    if not paths:
        raise FileNotFoundError(f"no curve_*.csv under {curve_dir}")
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        if "channel" not in d.columns:
            d["channel"] = p.stem.replace("curve_", "")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    if channels:
        df = df[df["channel"].isin(channels)]
    else:
        finest = df.sort_values("n_bins").groupby("channel").tail(1)
        keep = (finest.assign(_d=(finest["auroc"] - 0.5).abs())
                      .sort_values("_d", ascending=False)["channel"]
                      .head(max_channels).tolist())
        df = df[df["channel"].isin(keep)]

    fig, ax = plt.subplots(figsize=gfs.DOUBLE)
    roles = ["ours", "baseline", "control", "accent"]
    for i, (ch, sub) in enumerate(df.groupby("channel")):
        sub = sub.sort_values("n_bins")
        role = roles[i % len(roles)]
        ax.plot(sub["n_bins"], sub["auroc"], color=gfs.PALETTE[role],
                linestyle=gfs.LINESTYLES[role], marker=gfs.MARKERS[role],
                markersize=3.5, label=_short(ch))
    ax.axhline(0.5, color=gfs.PALETTE["chance"], linewidth=0.8,
               linestyle=(0, (1, 1)))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("conditioning strata")
    ax.set_ylabel("conditional AUROC")
    ax.legend(ncol=2, loc="best")
    ax.grid(axis="y")
    fig.tight_layout()
    res = gfs.save(fig, out_stem, source=[str(p) for p in paths],
                   note=f"dotted rule is chance; showing the {max_channels} "
                        f"channels furthest from chance at the finest strata")
    plt.close(fig)
    return res


# ------------------------------------------------------------------- ablation
def fig_ablation(ablations_csv, out_stem, *, method="kappa_bar",
                 control="density", gap_mark: float = 0.20) -> dict:
    """Method and control across the design grid, paired per variant.

    The argument lives in the variants where the two bars separate. A control
    that is unmoved on exactly the variants that destroy the method is not
    competing with the method, it is measuring something else, and that is
    legible only when both bars sit on the same axis.
    """
    df = pd.read_csv(ablations_csv)
    piv = df.pivot_table(index="variant", columns="signal", values="auroc_score",
                         aggfunc="first")
    for col in (method, control):
        if col not in piv.columns:
            raise KeyError(f"{col!r} not in {ablations_csv}")
    piv = piv.loc[sorted(piv.index, reverse=True)]
    y = np.arange(len(piv))
    h = 0.38

    # Horizontal bars, because eleven variant names on a vertical axis need
    # rotation, and rotated tick labels at the 9 pt floor run into each other at
    # column width. The orientation also matches the other bar figures.
    fig, ax = plt.subplots(figsize=gfs.DOUBLE_TALL)
    ax.barh(y + h / 2, piv[method], height=h, color=gfs.PALETTE["ours"],
            label=_short(method))
    b2 = ax.barh(y - h / 2, piv[control], height=h, color=gfs.PALETTE["control"],
                 label=f"{_short(control)} (control)")
    for b in b2:
        b.set_hatch("..")
    ax.axvline(0.5, color=gfs.PALETTE["chance"], linewidth=0.8,
               linestyle=(0, (1, 1)))
    gap = (piv[control] - piv[method]).to_numpy(dtype=float)
    for i, g in enumerate(gap):
        if g > gap_mark:
            ax.annotate("", xy=(float(piv[control].iloc[i]), i - h / 2),
                        xytext=(float(piv[method].iloc[i]), i + h / 2),
                        arrowprops=dict(arrowstyle="-", linewidth=0.9,
                                        color=gfs.PALETTE["baseline"]))
            ax.text(float(piv[control].iloc[i]) + 0.02, i, f"+{g:.2f}",
                    va="center", color=gfs.PALETTE["baseline"])
    ax.set_yticks(y)
    ax.set_yticklabels([_short(v) for v in piv.index])
    ax.set_xlabel("AUROC")
    ax.set_xlim(0.0, 1.18)
    ax.legend(loc="lower right", ncol=1)
    ax.grid(axis="x")
    fig.tight_layout()
    res = gfs.save(fig, out_stem, source=ablations_csv,
                   note=f"annotated variants are those where the control exceeds "
                        f"the method by more than {gap_mark:.2f} AUROC")
    plt.close(fig)
    return res


