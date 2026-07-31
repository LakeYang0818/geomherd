"""E17 real-data retrospective: hard gate + substrate feasibility calculator.

Two modes.

  gate      Read an E17 run's artifacts and check the preconditions that must
            hold before ANY number from that run is allowed into the paper.
            Exits non-zero on failure. Wire this into the run script so a
            degenerate run cannot silently produce a headline.

  feasible  Before spending compute, ask whether a candidate substrate
            configuration can support a co-activity agreement graph at all.
            This is the check that would have caught the current run in
            seconds rather than after a full pipeline execution.

Usage
-----
    python e17_gate.py gate  --results experiments/E17_realdata_retrospective/results
    python e17_gate.py feasible --density 0.0324 --window 24 --n-actions 3
    python e17_gate.py feasible --density 0.45 --window 48 --n-actions 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

# --------------------------------------------------------------------------
# thresholds. These are deliberately strict: a real-data claim in a paper
# whose entire premise is "we see the agent layer" cannot rest on a signal
# that is 26% degenerate.
# --------------------------------------------------------------------------
MAX_NAN_FRAC = 0.05          # fraction of buckets with undefined curvature
MAX_SATURATED_FRAC = 0.02    # fraction of buckets with |kappa| pinned at 1.0
MIN_CALM_SAMPLES = 30        # finite baseline samples needed to fit mu, sigma
MIN_Z_AT_ALARM = 3.0         # the alarm must actually be an excursion
MIN_BOOTSTRAP_OK = 200       # replicates needed for a usable CI


class Gate:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str) -> bool:
        self.rows.append((name, ok, detail))
        return ok

    def report(self) -> bool:
        width = max(len(r[0]) for r in self.rows) + 2
        print("=" * (width + 58))
        print(f"{'GATE':<{width}}{'RESULT':<9}DETAIL")
        print("=" * (width + 58))
        for name, ok, detail in self.rows:
            print(f"{name:<{width}}{'PASS' if ok else 'FAIL':<9}{detail}")
        allok = all(r[1] for r in self.rows)
        print("=" * (width + 58))
        print("OVERALL:", "PASS - result may be used" if allok
              else "FAIL - result must NOT enter the manuscript")
        return allok


# --------------------------------------------------------------------------
def run_gate(results_dir: str) -> bool:
    summ_p = os.path.join(results_dir, "summary.json")
    sig_p = os.path.join(results_dir, "signals.npz")
    for p in (summ_p, sig_p):
        if not os.path.exists(p):
            print(f"missing artifact: {p}", file=sys.stderr)
            return False

    s = json.load(open(summ_p))
    d = np.load(sig_p)
    g = Gate()

    if "curvature" not in d:
        print(f"signals.npz has keys {list(d.keys())}, expected 'curvature'",
              file=sys.stderr)
        return False
    c = np.asarray(d["curvature"], dtype=float)
    n = c.size
    finite = np.isfinite(c)

    meta = s.get("substrate_meta", {})
    detail = s.get("geometry_detail", "")
    window = _parse_window(detail, s)

    # --- G1 coverage -------------------------------------------------------
    nan_frac = 1.0 - finite.mean()
    g.check("G1 curvature coverage", nan_frac <= MAX_NAN_FRAC,
            f"{int((~finite).sum())}/{n} undefined = {nan_frac:.1%} "
            f"(limit {MAX_NAN_FRAC:.0%})")

    # --- G2 saturation -----------------------------------------------------
    sat = int(np.sum(np.isclose(np.abs(c[finite]), 1.0)))
    sat_frac = sat / max(n, 1)
    g.check("G2 no kappa saturation", sat_frac <= MAX_SATURATED_FRAC,
            f"{sat}/{n} pinned at |kappa|=1.0 = {sat_frac:.1%} "
            f"(limit {MAX_SATURATED_FRAC:.0%}) "
            f"-- saturation means isolated dyads, not coordination")

    # --- G3 baseline window clears the warm-up -----------------------------
    calm_end = s.get("calm_end_bucket")
    if calm_end is None:
        g.check("G3 baseline vs warm-up", False, "calm_end_bucket absent")
    elif window is None:
        g.check("G3 baseline vs warm-up", False,
                "could not determine graph window from summary")
    else:
        ok = calm_end > window
        g.check("G3 baseline vs warm-up", ok,
                f"calm_end={calm_end}, graph window={window} -> "
                + ("baseline starts after warm-up"
                   if ok else
                   "BASELINE LIES INSIDE THE WARM-UP: mean/std of an "
                   "all-NaN slice -> every z-score is NaN"))

    # --- G4 baseline has enough finite samples -----------------------------
    if calm_end is not None:
        calm = c[:calm_end]
        n_ok = int(np.isfinite(calm).sum())
        g.check("G4 baseline sample count", n_ok >= MIN_CALM_SAMPLES,
                f"{n_ok} finite of {calm_end} (need {MIN_CALM_SAMPLES})")

    # --- G5 onset is not pinned to an array boundary -----------------------
    onset = s.get("onset_bucket")
    ok = onset is not None and 0 < onset < n - 1
    g.check("G5 onset interior", ok,
            f"onset_bucket={onset} of {n} -> "
            + ("interior" if ok else
               "PINNED TO BOUNDARY: the onset rule is satisfied at "
               "initialisation, so every lead time measured against it "
               "is an artifact"))

    # --- G6 alarm is not the first defined sample --------------------------
    alarm = s.get("curvature_alarm_bucket")
    first_finite = int(np.argmax(finite)) if finite.any() else -1
    ok = alarm is not None and alarm > first_finite + 1
    g.check("G6 alarm not warm-up edge", ok,
            f"alarm={alarm}, first finite curvature at {first_finite} -> "
            + ("genuine excursion" if ok else
               "ALARM FIRES ON THE FIRST DEFINED SAMPLE: this is the "
               "warm-up boundary, not a detection"))

    # --- G7 z at alarm is a real excursion ---------------------------------
    if calm_end is not None and alarm is not None and alarm < n:
        calm = c[:calm_end]
        calm = calm[np.isfinite(calm)]
        if calm.size >= 2 and np.isfinite(c[alarm]):
            z = (c[alarm] - calm.mean()) / calm.std(ddof=1)
            ok = np.isfinite(z) and z > MIN_Z_AT_ALARM
            g.check("G7 z at alarm", ok,
                    f"z={z:.2f} (need > {MIN_Z_AT_ALARM})")
        else:
            g.check("G7 z at alarm", False,
                    "cannot compute: baseline empty or curvature NaN at alarm")

    # --- G8 threshold calibration did not collapse to a search bound -------
    det = s.get("detector", {})
    hs = [v for k, v in det.items() if k.startswith("h_")]
    if hs:
        collapsed = len(set(round(float(h), 6) for h in hs)) == 1 and len(hs) > 1
        near_bound = any(abs(float(h) - 0.5) < 1e-9 for h in hs)
        ok = not (collapsed and near_bound)
        g.check("G8 threshold calibration", ok,
                f"h values {[round(float(h), 4) for h in hs]} -> "
                + ("distinct" if ok else
                   "ALL COLLAPSED TO THE SEARCH LOWER BOUND: the FAR "
                   "targeting never converged"))

    # --- G9 price comparator actually fired --------------------------------
    pa = s.get("price_alarm_bucket")
    g.check("G9 price comparator fired", pa is not None,
            f"price_alarm_bucket={pa} -> "
            + ("ok" if pa is not None else
               "NEVER FIRED: 'curvature precedes price' cannot be "
               "evaluated on this run at all"))

    # --- G10 bootstrap ------------------------------------------------------
    nb = s.get("n_bootstrap_ok", 0)
    g.check("G10 bootstrap replicates", nb >= MIN_BOOTSTRAP_OK,
            f"n_bootstrap_ok={nb} (need {MIN_BOOTSTRAP_OK}) -> no CI otherwise")

    # --- context -----------------------------------------------------------
    dens = meta.get("action_density")
    if dens is not None and window:
        print()
        _feasibility(float(dens), int(window), 3, label="THIS RUN")

    print()
    return g.report()


def _parse_window(detail: str, summary: dict) -> int | None:
    if "window=" in detail:
        try:
            return int(detail.split("window=")[1].split(",")[0].split()[0])
        except (ValueError, IndexError):
            pass
    return summary.get("window") or summary.get("graph_window")


# --------------------------------------------------------------------------
def _feasibility(density: float, window: int, n_actions: int,
                 label: str = "CANDIDATE") -> bool:
    """Can a co-activity agreement graph even be estimated here?

    For a pair (i, j) over a window of W buckets, with per-agent per-bucket
    action probability p and |A| action classes, the expected number of
    *co-active agreements* under the null is  W * p^2 / |A|.

    Below ~3 the agreement weight has no resolution: most pairs get 0 (edge
    absent) and the few that get 1 get w = 1.0 exactly, which drives the
    Ollivier-Ricci curvature to +1 on isolated dyads. That is precisely the
    saturation-plus-NaN pattern a degenerate run shows.
    """
    p = density
    expected = window * p * p / n_actions
    print(f"--- SUBSTRATE FEASIBILITY [{label}] ---")
    print(f"  per-agent per-bucket action probability p : {p:.4f}")
    print(f"  co-activity window W (buckets)            : {window}")
    print(f"  action alphabet |A|                       : {n_actions}")
    print(f"  E[co-active agreements per pair] = W p^2/|A| = {expected:.3f}")
    if expected >= 3.0:
        verdict = "OK - agreement weight has resolution"
        ok = True
    elif expected >= 1.0:
        verdict = "MARGINAL - weights quantised to a few levels, expect noise"
        ok = False
    else:
        verdict = ("DEGENERATE - most pairs never co-act; surviving edges "
                   "get w=1.0 -> kappa saturates at +1 and the graph "
                   "fragments into NaN")
        ok = False
    print(f"  verdict: {verdict}")
    if not ok:
        need_p = (3.0 * n_actions / window) ** 0.5
        need_w = 3.0 * n_actions / (p * p) if p > 0 else float("inf")
        print(f"  to reach E=3 you need EITHER p >= {need_p:.3f} "
              f"at W={window}, OR W >= {need_w:.0f} buckets at p={p:.4f}")
    print()
    return ok


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gate", help="check an E17 run's artifacts")
    g.add_argument("--results", required=True,
                   help="directory holding summary.json and signals.npz")

    f = sub.add_parser("feasible", help="check a candidate substrate config")
    f.add_argument("--density", type=float, required=True,
                   help="action_density: P(an agent acts in a bucket)")
    f.add_argument("--window", type=int, required=True,
                   help="co-activity window in buckets")
    f.add_argument("--n-actions", type=int, default=3,
                   help="size of the action alphabet |A| (default 3)")

    a = ap.parse_args()
    if a.cmd == "gate":
        return 0 if run_gate(a.results) else 1
    return 0 if _feasibility(a.density, a.window, a.n_actions) else 1


if __name__ == "__main__":
    raise SystemExit(main())

