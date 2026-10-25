
"""How much room does the design leave the detector? Answered without simulating.

WO-6 measured the thing that invalidates every lead number in the study: the
median trajectory offers **3 snapshots** between the end of the baseline window
and the event. Dead time before an alarm is even possible is
`window + baseline_steps` = 450 simulator steps; the median event lands at
about 520. A claimed lead of 213 steps is not merely unsupported, it is
arithmetically unavailable to a median trajectory.

That makes the anticipation question **unanswerable** in this configuration
rather than answered negatively, and it is why L3 is not graded as a failure. A
negative result requires an experiment capable of producing a positive one.

**Why this needs no new simulation.** Two quantities pin the whole design:

* `order_parameter` is cached at full step resolution on every trace, so the
  event time under ANY `theta_event` is a re-read, not a re-run;
* the event time is in simulator STEPS and the snapshot grid is
  `snap_times[k] = window + k * snap_every`, so tau* under any cadence is
  arithmetic on a number already in the cache.

Hundreds of candidate designs can therefore be scored in a second, and only the
two or three that clear A13 need the ~7 minutes of geometry each. The
alternative -- guessing a configuration, spending the compute, and discovering
the runway afterwards -- is what produced the current cache.

**One honest caveat, and it is not small.** Sweeping `theta_event` buys runway by
**changing what the event is**. A higher threshold is a more complete herd:
later, easier to see coming, and less useful as an early warning. It also drops
the trajectories that never cross, so the eligible set shrinks while the recall
ceiling rises -- two movements that flatter a table if only one is reported.
`evaluate_design` returns both, and the gate prints both. A theta sweep is a
sensitivity curve to publish, never a knob to turn once.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.cache import TraceCache

__all__ = ["DesignPoint", "TraceFacts", "load_facts", "event_times",
           "evaluate_design", "scan", "config_patch", "A13_MIN_WINDOW",
           "A13_MIN_CEILING", "current_design"]

#: A13 thresholds. Ten snapshots is the smallest window in which a lead can be
#: distinguished from a rounding error at this cadence; the ceiling is what makes
#: a recall number readable against 1.0 instead of against itself.
A13_MIN_WINDOW = 10
A13_MIN_CEILING = 0.90


@dataclass(frozen=True)
class DesignPoint:
    window: int
    snap_every: int
    baseline_steps: int
    theta_event: float

    @property
    def dead_time_steps(self) -> int:
        """Steps before an alarm is possible at all: the graph window plus the baseline."""
        return int(self.window) + int(self.baseline_steps)

    def label(self) -> str:
        return (f"w{self.window}/s{self.snap_every}/b{self.baseline_steps}"
                f"/th{self.theta_event:g}")


@dataclass
class TraceFacts:
    """The two arrays every design question reduces to."""
    order_parameters: list          # (n,) arrays of length `horizon`
    supercritical: np.ndarray
    sweep_value: np.ndarray
    seeds: np.ndarray
    horizon: int
    source_hash: str
    source_window: int
    source_snap_every: int
    source_theta: float | None = None

    @property
    def n(self) -> int:
        return len(self.order_parameters)


def load_facts(cache: str | Path, content_hash: str,
               limit: int | None = None) -> TraceFacts:
    """Order parameters and identity, straight from the cache. No Slate, no orientation.

    The oriented Slate is the wrong object here: it carries tau* already
    projected into ONE snapshot grid, and the whole point is to reproject it.
    """
    c = TraceCache(cache, mode="readonly")
    root = Path(cache) / content_hash
    files = sorted(root.glob("*.npz"))
    if limit:
        files = files[:limit]
    ops, sup, sv, sd = [], [], [], []
    win = snap = None
    horizon = 0
    for f in files:
        rec = c.load(f"{content_hash}/{f.stem}")
        if rec is None:
            continue
        op = np.asarray(rec.order_parameter, dtype=float)
        ops.append(op)
        horizon = max(horizon, int(op.size))
        sup.append(bool(rec.supercritical))
        sv.append(float(rec.sweep_value))
        sd.append(int(rec.seed))
        if win is None and rec.snap_times.size:
            snap = int(np.diff(rec.snap_times)[0]) if rec.snap_times.size > 1 else 1
            win = int(rec.snap_times[0])
    if not ops:
        raise FileNotFoundError(f"no readable traces under {root}")
    return TraceFacts(ops, np.asarray(sup, bool), np.asarray(sv, float),
                      np.asarray(sd, int), horizon, content_hash,
                      int(win or 0), int(snap or 1))


def event_times(facts: TraceFacts, theta: float) -> np.ndarray:
    """First step at which the order parameter EXCEEDS theta; -1 if never.

    Reproduces `SubstrateOutput.event_time` exactly, including the strict
    inequality. Matching it matters: a `>=` here would shift every event by one
    step and quietly change the recall ceiling.
    """
    out = np.full(facts.n, -1, dtype=int)
    for i, op in enumerate(facts.order_parameters):
        idx = np.flatnonzero(op > float(theta))
        if idx.size:
            out[i] = int(idx[0])
    return out


def _tau_star_snapshots(event_t: np.ndarray, window: int, snap_every: int,
                        n_snapshots: int) -> np.ndarray:
    """Project a step-space event time onto a snapshot grid.

    Reproduces the adapter: tau* is the first snapshot whose TIME is at or after
    the event, where snap_times[k] = window + k * snap_every. Events after the
    last snapshot are -1, exactly as a trace with no realised event is.
    """
    tau = np.full(event_t.shape, -1, dtype=int)
    ok = event_t >= 0
    k = np.ceil((event_t[ok] - window) / float(snap_every))
    k = np.clip(k, 0, None).astype(int)
    k = np.where(k < n_snapshots, k, -1)
    tau[ok] = k
    return tau


def evaluate_design(facts: TraceFacts, dp: DesignPoint) -> dict:
    """Everything A13 asks, for one design, from the cached order parameters."""
    T = int(np.floor((facts.horizon - dp.window) / dp.snap_every)) + 1
    if T < 4:
        return {**asdict(dp), "design": dp.label(), "n_snapshots": T,
                "feasible": False, "reason": "fewer than 4 snapshots"}
    baseline_w = int(np.ceil(dp.baseline_steps / float(dp.snap_every)))
    baseline_w = max(2, min(baseline_w, T - 2))
    et = event_times(facts, dp.theta_event)
    tau = _tau_star_snapshots(et, dp.window, dp.snap_every, T)
    elig = tau >= 0
    n_elig = int(elig.sum())
    t = tau[elig].astype(float)
    reachable = t > baseline_w
    win = t - baseline_w
    return {
        **asdict(dp),
        "design": dp.label(),
        "dead_time_steps": dp.dead_time_steps,
        "n_snapshots": T,
        "baseline_w": baseline_w,
        "baseline_fraction": float(baseline_w / T),
        # Both movements, always together: raising theta lifts the ceiling AND
        # shrinks the eligible set, and reporting only the first flatters it.
        "n_eligible": n_elig,
        "eligible_fraction": float(n_elig / facts.n),
        "tau_star_median_snap": float(np.median(t)) if t.size else np.nan,
        "tau_star_min_snap": float(t.min()) if t.size else np.nan,
        "n_before_baseline": int((~reachable).sum()),
        "recall_ceiling": float(reachable.mean()) if t.size else np.nan,
        "median_detection_window": float(np.median(win)) if t.size else np.nan,
        "median_detection_window_steps": float(np.median(win) * dp.snap_every)
        if t.size else np.nan,
        "p25_detection_window": float(np.percentile(win, 25)) if t.size else np.nan,
        "feasible": True,
        "clears_a13": bool(t.size and np.median(win) >= A13_MIN_WINDOW
                           and float(reachable.mean()) >= A13_MIN_CEILING),
    }


def current_design(facts: TraceFacts, baseline_steps: int = 350,
                   theta: float = 0.5) -> DesignPoint:
    """The design the cache was built under, for the self-check."""
    return DesignPoint(facts.source_window, facts.source_snap_every,
                       baseline_steps, theta)


def scan(facts: TraceFacts, windows=(25, 50, 100), snap_everys=(5, 10, 20),
         baseline_steps=(150, 250, 350), thetas=(0.5,)) -> pd.DataFrame:
    """Score the whole grid. Cheap: no geometry, no simulation, no transport."""
    rows = [evaluate_design(facts, DesignPoint(w, s, b, th))
            for w, s, b, th in product(windows, snap_everys, baseline_steps, thetas)]
    df = pd.DataFrame([r for r in rows if r.get("feasible")])
    if len(df):
        # Rank by runway first, then by keeping theta as low as possible: runway
        # bought by redefining the event is worth less than runway bought by
        # reducing dead time, and the ordering should say so.
        df = df.sort_values(["clears_a13", "theta_event", "median_detection_window"],
                            ascending=[False, True, False])
    return df.reset_index(drop=True)


def config_patch(dp: DesignPoint) -> str:
    """The YAML fragment for this design, to paste into an experiment config."""
    return (f"# runway: dead time {dp.dead_time_steps} steps "
            f"({dp.window} window + {dp.baseline_steps} baseline)\n"
            f"substrate:\n"
            f"  theta_event: {dp.theta_event:g}\n"
            f"alarm_rule:\n"
            f"  snap_every: {dp.snap_every}\n"
            f"  agent_graph:\n"
            f"    window: {dp.window}\n")


def write_preregistration(path: str | Path, dp: DesignPoint, row: dict,
                          primary: str, comparators: list[str]) -> Path:
    """Declare the reading BEFORE the runs, and put it on disk with a timestamp.

    The current negative paired result may be a design artifact. If the rebuilt
    design turns it positive, that has to be reported as a design correction
    found this way -- not presented as though the runway had always been
    adequate. Writing the reading down first is what makes the difference
    checkable by someone who was not here.
    """
    import datetime as _dt
    doc = {
        "written_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "design": asdict(dp),
        "predicted_runway": {k: row.get(k) for k in
                             ("median_detection_window", "recall_ceiling",
                              "n_eligible", "baseline_w", "n_snapshots")},
        "primary_channel": primary,
        "comparators": comparators,
        "readings_declared_in_advance": {
            "paired_advantage_stays_negative":
                "L2 is dead. Remove 'before' from the abstract permanently and "
                "report coverage at matched FAR instead. The censored-frontier "
                "win stands and is a recall claim.",
            "paired_advantage_turns_positive":
                "The earlier negative was a design artifact of a 3-snapshot "
                "runway. Report the lead AND report that it was found by fixing "
                "the runway, with the old configuration shown alongside.",
            "curvature_still_loses_to_free_structure_statistics":
                "A14 fails on an adequate design, so it is not a runway "
                "artifact. Detection is demoted to a sanity check; the paper is "
                "about mechanism separation, per the MODEL_GOALS A7 fallback.",
            "curvature_beats_free_structure_statistics":
                "A14 passes. That is the geometry claim, and it is the headline.",
        },
        "not_permitted": [
            "re-running the grid to find a design that makes the number larger",
            "reporting a theta sweep as a single chosen point",
            "reading recall against 1.0 rather than against the recall ceiling",
        ],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=2))
    return p


