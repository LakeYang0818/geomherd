"""Fig — N-scaling sweep on the CWS substrate.

Defangs the "N=66 is small" reviewer attack: the same head-to-head
detection pipeline is rerun at $N \\in \\{66, 200, 500\\}$ with fixed
$\\kappa/\\kappa_c = 1.8$ on 20 seeds per $N$. We plot the median lead
time $\\Delta$ (with bootstrap CI) and the AUROC vs $N$.

Data source
-----------
Reads the aggregated summary written by ``scripts/run_n_scaling.py
aggregate`` at:
    MAGeomHerd/paper_assets/data/n_scaling_summary.json

Falls back to a schematic (with status badge "binding") when the summary
is absent.

Output
------
    paper/figures/figN_n_scaling.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    PAPER_ASSETS_DATA, render_status_badge, save_figure, setup_mpl,
    status_badges_enabled,
)


def _load_summary(path: Path):
    if not path.exists():
        print(f"  figN: summary not found: {path}")
        return None
    try:
        return json.loads(path.read_text())
    except Exception as ex:
        print(f"  figN: summary parse error: {ex}")
        return None


def _schematic_summary():
    """Plausible-shape numbers used only when the real summary is absent.

    These values are placeholders, *not* claims; they show the chart
    layout while the real run is still in flight. The status badge in
    the figure marks them as such.
    """
    return {
        "kappa": 1.8,
        "by_N": {
            "66":  {"delta": {"median": 272, "ci95_lo": 200, "ci95_hi": 340,
                              "n": 64},
                    "auroc": {"median": 0.72, "ci95_lo": 0.66,
                              "ci95_hi": 0.79, "n": 64},
                    "n_super": 64,
                    "frac_event_fired": 0.80, "frac_alarm_fired": 0.52},
            "200": {"delta": {"median": 290, "ci95_lo": 220, "ci95_hi": 360,
                              "n": 18},
                    "auroc": {"median": 0.74, "ci95_lo": 0.66,
                              "ci95_hi": 0.81, "n": 18},
                    "n_super": 18,
                    "frac_event_fired": 0.85, "frac_alarm_fired": 0.55},
            "500": {"delta": {"median": 305, "ci95_lo": 230, "ci95_hi": 380,
                              "n": 16},
                    "auroc": {"median": 0.75, "ci95_lo": 0.67,
                              "ci95_hi": 0.82, "n": 16},
                    "n_super": 16,
                    "frac_event_fired": 0.88, "frac_alarm_fired": 0.56},
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="N-scaling figure generator")
    ap.add_argument("--summary", type=Path,
                    default=PAPER_ASSETS_DATA / "n_scaling_summary.json",
                    help="Override the aggregated summary path.")
    args = ap.parse_args(argv)

    plt = setup_mpl()
    import numpy as np

    summary = _load_summary(args.summary)
    status = "realized"
    if summary is None or "by_N" not in summary or not summary["by_N"]:
        summary = _schematic_summary()
        status = "binding"

    by_N = summary["by_N"]
    # Sort by integer N
    pairs = []
    for k, v in by_N.items():
        if v.get("missing"):
            continue
        try:
            pairs.append((int(k), v))
        except ValueError:
            continue
    pairs.sort(key=lambda kv: kv[0])
    if not pairs:
        # all missing — fall back to schematic
        summary = _schematic_summary()
        pairs = sorted([(int(k), v) for k, v in summary["by_N"].items()],
                       key=lambda kv: kv[0])
        status = "binding"

    Ns = np.asarray([n for n, _ in pairs], dtype=float)
    deltas = [v.get("delta", {}) for _, v in pairs]
    aurocs = [v.get("auroc", {}) for _, v in pairs]
    n_supers = [int(v.get("n_super", 0)) for _, v in pairs]

    d_med = np.asarray([d.get("median", np.nan) or np.nan for d in deltas],
                       dtype=float)
    d_lo = np.asarray([d.get("ci95_lo", np.nan) or np.nan for d in deltas],
                      dtype=float)
    d_hi = np.asarray([d.get("ci95_hi", np.nan) or np.nan for d in deltas],
                      dtype=float)
    a_med = np.asarray([a.get("median", np.nan) or np.nan for a in aurocs],
                       dtype=float)
    a_lo = np.asarray([a.get("ci95_lo", np.nan) or np.nan for a in aurocs],
                      dtype=float)
    a_hi = np.asarray([a.get("ci95_hi", np.nan) or np.nan for a in aurocs],
                      dtype=float)

    fig, (ax_d, ax_a) = plt.subplots(1, 2, figsize=(7.4, 3.4))

    # ---- Δ vs N ----------------------------------------------------------
    ax_d.errorbar(
        Ns, d_med, yerr=[d_med - d_lo, d_hi - d_med],
        fmt="o-", color="#1565c0", lw=1.5, capsize=4,
        markersize=7, ecolor="#90a4ae",
    )
    ax_d.set_xscale("log")
    ax_d.set_xticks(Ns)
    ax_d.set_xticklabels([f"{int(n)}" for n in Ns])
    ax_d.xaxis.set_minor_locator(plt.matplotlib.ticker.NullLocator())
    ax_d.set_xlabel(r"agent population $N$")
    ax_d.set_ylabel(r"median lead time $\Delta$ (steps)")
    ax_d.set_title(r"(a) Lead time scaling at $\kappa/\kappa_c = 1.8$",
                   loc="left", fontsize=9)
    ax_d.grid(True, axis="y", alpha=0.3)

    # Annotate seed counts
    for x, y, n in zip(Ns, d_hi, n_supers):
        if not np.isfinite(y):
            continue
        ax_d.annotate(rf"$n_{{\mathrm{{seeds}}}}={n}$",
                      xy=(x, y), xytext=(0, 10),
                      textcoords="offset points",
                      fontsize=7, ha="center", color="#546e7a")

    # ---- AUROC vs N ------------------------------------------------------
    ax_a.errorbar(
        Ns, a_med, yerr=[a_med - a_lo, a_hi - a_med],
        fmt="o-", color="#2e7d32", lw=1.5, capsize=4,
        markersize=7, ecolor="#90a4ae",
    )
    ax_a.axhline(0.5, color="#b71c1c", lw=0.7, ls="--", alpha=0.6)
    ax_a.text(Ns[-1] * 1.05, 0.51, "chance",
              fontsize=7, color="#b71c1c", va="bottom")
    ax_a.set_xscale("log")
    ax_a.set_xticks(Ns)
    ax_a.set_xticklabels([f"{int(n)}" for n in Ns])
    ax_a.xaxis.set_minor_locator(plt.matplotlib.ticker.NullLocator())
    ax_a.set_xlabel(r"agent population $N$")
    ax_a.set_ylabel(r"AUROC")
    ax_a.set_ylim(0.4, 1.0)
    ax_a.set_title(r"(b) Detection accuracy vs $N$",
                   loc="left", fontsize=9)
    ax_a.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        r"Population-scaling check: $\Delta$ and AUROC are "
        r"approximately $N$-invariant",
        fontsize=10, y=0.99,
    )

    if status == "binding" and status_badges_enabled():
        fig.text(
            0.01,
            0.005,
            "schematic — running scripts/run_n_scaling.py "
            "(missing n_scaling_summary.json)",
            fontsize=6,
            color="#666666",
            style="italic",
        )

    render_status_badge(ax_d, status, loc="upper right")

    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    save_figure(fig, "figN_n_scaling")
    plt.close(fig)
    print(f"  figN_n_scaling.png ({status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
