
"""Per-trajectory bookkeeping, and the tripwire that makes an impossible n loud.

**INT-2, stated as arithmetic.** A paired comparison can only run on
trajectories where *both* detectors fired before the event, so

    n_paired  <=  min(recall_a, recall_b) * n_eligible  <=  n_eligible

A reported n above that ceiling cannot exist, whatever p-value sits beside it.
This is what catches "361 paired trajectories" against 240 eligible ones. The
check is arithmetic rather than statistical, so it needs no assumptions and
admits no argument: `check_reported_n` either passes or raises with the bound
it violated.

**The trajectory audit** is the table the ceiling is computed from, and it
answers A5 directly: does an event actually occur, per sweep level, and does the
sweep parameter agree with the realised event. Where it does not, the parameter
label answers "was the system fragile" while the detector is being scored on
"did coordination happen", and those are different questions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .adapter import Slate

__all__ = ["trajectory_audit", "reported_n_bound", "check_reported_n",
           "ReportedNError", "paired_set_report"]


class ReportedNError(AssertionError):
    """A published n exceeds the number of trajectories that can possibly pair."""


def trajectory_audit(sl: Slate) -> pd.DataFrame:
    """One row per trajectory: identity, both labels, tau*, and their agreement.

    Written to disk so any published count can be recomputed from it rather than
    quoted. A number that cannot be regenerated from this file is withdrawn, not
    defended.
    """
    n = sl.n
    sv = sl.sweep_value if sl.sweep_value is not None else np.zeros(n)
    sd = sl.seeds if sl.seeds is not None else np.arange(n)
    df = pd.DataFrame({
        "row": np.arange(n),
        "sweep_value": np.asarray(sv, dtype=float),
        "seed": np.asarray(sd, dtype=int),
        "parameter_label": sl.parameter_label.astype(bool),
        "event_label": sl.event_label.astype(bool),
        "tau_star_snap": sl.tau_star.astype(int),
        "tau_star_steps": np.where(sl.tau_star >= 0,
                                   sl.tau_star * sl.snap_stride, -1).astype(int),
        "horizon_snap": np.full(n, sl.horizon, dtype=int),
    })
    df["labels_agree"] = df["parameter_label"] == df["event_label"]
    df.attrs["n_parameter_positive"] = int(df["parameter_label"].sum())
    df.attrs["n_event_positive"] = int(df["event_label"].sum())
    df.attrs["n_disagree"] = int((~df["labels_agree"]).sum())
    df.attrs["snap_stride"] = int(sl.snap_stride)
    return df


def reported_n_bound(recall_a: float, recall_b: float, n_eligible: int) -> int:
    """The largest paired set two recalls permit on `n_eligible` trajectories."""
    ra = 0.0 if not np.isfinite(recall_a) else float(recall_a)
    rb = 0.0 if not np.isfinite(recall_b) else float(recall_b)
    return int(np.floor(min(ra, rb) * int(n_eligible)))


def check_reported_n(reported: int, recall_a: float, recall_b: float,
                     n_eligible: int, context: str = "") -> dict:
    """Raise if `reported` exceeds what the two recalls permit. Not optional.

    Returns the bound when it passes, so the caller can print the headroom
    rather than only the absence of a failure.
    """
    bound = reported_n_bound(recall_a, recall_b, n_eligible)
    ok = int(reported) <= bound
    result = {"reported_n": int(reported), "cofire_bound": bound,
              "n_eligible": int(n_eligible), "recall_a": float(recall_a),
              "recall_b": float(recall_b), "ok": bool(ok), "context": context}
    if not ok:
        raise ReportedNError(
            f"{context or 'reported n'}: n={int(reported)} exceeds the co-fire "
            f"ceiling {bound} = floor(min({recall_a:.3f}, {recall_b:.3f}) x "
            f"{int(n_eligible)}). A paired test cannot run on more trajectories "
            "than both detectors fired on. Withdraw the number until it "
            "recomputes from trajectory_audit.csv.")
    return result


def paired_set_report(sl: Slate, claims: dict | None = None,
                      label: str = "event") -> dict:
    """The eligible-set arithmetic, plus any published n it is asked to verify.

    `claims` maps a description to (reported_n, recall_a, recall_b). Failures are
    collected rather than raised one at a time, so a single run reports every
    impossible number instead of stopping at the first.
    """
    y = sl.label(label)
    elig = int((sl.tau_star >= 0).sum())
    out = {"label": label, "n_traces": sl.n, "n_eligible": elig,
           "n_label_positive": int(y.sum()),
           "max_possible_paired_n": elig, "checks": [], "violations": []}
    for ctx, (rep, ra, rb) in (claims or {}).items():
        try:
            out["checks"].append(check_reported_n(rep, ra, rb, elig, ctx))
        except ReportedNError as exc:
            out["violations"].append(str(exc))
            out["checks"].append({"context": ctx, "reported_n": int(rep),
                                  "cofire_bound": reported_n_bound(ra, rb, elig),
                                  "ok": False})
    return out


