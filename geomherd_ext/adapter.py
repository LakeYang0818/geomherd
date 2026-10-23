
"""Frozen cache -> Slate. Read-only; changes nothing in the repo.

The on-disk contract is fixed by `geomherd/cache/traces.py`:

    cache/traces/<content_hash>/sw<sweep>_seed<NNNNN>.npz
        snap_times        (T,)  int    -- SIMULATOR STEPS at each snapshot
        order_parameter   (H,)  float
        sig_<name>        (T,)  float
        __meta__          json  -- event_t (SIMULATOR STEPS), sweep_value, seed,
                                   supercritical, meta

Three traps this module exists to close, all of them silent:

1. **Units.** `signals` are indexed by snapshot; `event_t` is in simulator
   steps. Differencing them without the stride multiplies every lead by 10.
   `tau_star` is returned as a SNAPSHOT index and `snap_stride` is recorded.
2. **Two labels.** `supercritical` is the *parameter* label (was the system
   fragile); `event_label` is the *realised* label (did coordination happen).
   Both are carried; the frontier scores against the second.
3. **Orientation.** Every series is rewritten so larger = more alarming, once,
   here — so nothing downstream has to remember which comparator is inverted.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from geomherd.pipelines.schema import GUARDED_OF, REPORTED_SIGNALS

from .orient import HIGHER_IS_ALARM, orient

__all__ = ["Slate", "probe", "format_probe", "load_slate", "list_hashes",
           "select_tranche",
           "REPORTED_SIGNALS", "GUARDED_OF"]


@dataclass
class Slate:
    scores: dict                    # name -> (n, T) ORIENTED continuous series
    raw: dict                       # name -> (n, T) as stored, for auditing
    tau_star: np.ndarray            # (n,) event index in SNAPSHOT space, -1 if none
    event_label: np.ndarray         # (n,) bool: an event was realised
    parameter_label: np.ndarray     # (n,) bool: kappa > kappa_c
    snap_stride: int = 1
    sweep_value: np.ndarray | None = None
    seeds: np.ndarray | None = None
    content_hash: str = ""
    stride_warning: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.tau_star.size)

    @property
    def horizon(self) -> int:
        return int(next(iter(self.scores.values())).shape[1]) if self.scores else 0

    def label(self, kind: str = "event") -> np.ndarray:
        if kind == "event":
            return self.event_label
        if kind == "parameter":
            return self.parameter_label
        raise ValueError("label kind must be 'event' or 'parameter'")


# ------------------------------------------------------------------------ io
def list_hashes(cache: str | Path) -> dict[str, int]:
    root = Path(cache)
    if not root.exists():
        raise FileNotFoundError(f"no cache at {root}")
    return {d.name: len(list(d.glob("*.npz")))
            for d in sorted(root.iterdir()) if d.is_dir()}



def select_tranche(cache: str | Path, verbose: bool = False) -> str:
    """Pick a tranche when none was pinned: richest schema first, then size.

    Trace count alone is not enough. The WO-4 run left 943b3ec (pre-wo4, 16
    signals) and ea157f31 (wo4.1, 33 signals) both at 800 traces, so `max()` on
    the count broke the tie in sort order and silently returned the stale
    tranche. Ordering on (number of signals, number of traces) puts the schema
    the study is about first.

    This is the single source of truth for the choice. Pin --hash explicitly for
    anything that goes in the paper; this is a floor, not a substitute.
    """
    counts = list_hashes(cache)
    if not counts:
        raise FileNotFoundError(f"no content-hash directories under {cache}")
    probes = {}
    for h in counts:
        try:
            probes[h] = probe(cache, h)
        except Exception:  # noqa: BLE001 - an unreadable tranche is not a fatal error here
            pass
    if not probes:
        return max(counts, key=lambda k: counts[k])
    h = max(probes, key=lambda k: (len(probes[k]["signal_keys"]),
                                   probes[k]["n_traces"]))
    if verbose:
        print(f"  no --hash given; selected {h} by (n_signals, n_traces). Pin it "
              "explicitly for anything that goes in the paper.")
    return h


def _files(cache: str | Path, content_hash: str | None) -> tuple[str, list[Path]]:
    counts = list_hashes(cache)
    if not counts:
        raise FileNotFoundError(f"no content-hash directories under {cache}")
    if content_hash is None:
        content_hash = select_tranche(cache)
    files = sorted((Path(cache) / content_hash).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no traces under {cache}/{content_hash}")
    return content_hash, files


def _read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        sig = {k[4:]: np.asarray(z[k], dtype=float)
               for k in z.files if k.startswith("sig_")}
        return {"snap_times": np.asarray(z["snap_times"], dtype=int),
                "order_parameter": np.asarray(z["order_parameter"], dtype=float),
                "signals": sig, "meta": meta}


# --------------------------------------------------------------------- probe
def probe(cache: str | Path, content_hash: str | None = None) -> dict:
    """Describe what the cache can and cannot support, without building anything."""
    h, files = _files(cache, content_hash)
    recs = [_read(f) for f in files]
    keys = sorted({k for r in recs for k in r["signals"]})
    strides = Counter(int(np.diff(r["snap_times"])[0])
                      for r in recs if r["snap_times"].size > 1)
    all_nan = [k for k in keys
               if all(not np.isfinite(r["signals"].get(k, np.array([np.nan]))).any()
                      for r in recs)]
    const = [k for k in keys
             if k not in all_nan
             and all(float(np.nanstd(r["signals"][k])) == 0.0
                     for r in recs if k in r["signals"])]
    sup = sum(1 for r in recs if bool(r["meta"]["supercritical"]))
    ev = sum(1 for r in recs if int(r["meta"]["event_t"]) >= 0)
    ev_sub = sum(1 for r in recs
                 if int(r["meta"]["event_t"]) >= 0 and not bool(r["meta"]["supercritical"]))
    n_sub = len(recs) - sup
    return {
        "root": str(cache), "content_hash": h, "all_hashes": list_hashes(cache),
        "n_traces": len(recs),
        "signal_keys": keys,
        "snapshot_counts": dict(Counter(int(r["snap_times"].size) for r in recs)),
        "snap_strides": dict(strides),
        "all_nan_signals": all_nan,
        "constant_signals": const,
        "missing_reported": [s for s in REPORTED_SIGNALS if s not in keys],
        "signal_schema": sorted({str(r["meta"].get("meta", {}).get("signal_schema",
                                                                  "pre-wo4"))
                                 for r in recs}),
        "guarded_pairs_present": sorted(g for g, u in GUARDED_OF.items()
                                        if g in keys and u in keys),
        "unknown_orientation": [k for k in keys if k not in HIGHER_IS_ALARM],
        "sweep_values": sorted({float(r["meta"]["sweep_value"]) for r in recs}),
        "n_supercritical": sup, "n_subcritical": n_sub,
        "n_with_event": ev,
        "subcritical_event_rate": (ev_sub / n_sub) if n_sub else float("nan"),
    }


def format_probe(p: dict) -> str:
    L = [f"cache            : {p['root']}  hash {p['content_hash']}",
         f"all hashes       : {p['all_hashes']}",
         f"traces           : {p['n_traces']}  "
         f"({p['n_supercritical']} super / {p['n_subcritical']} sub)",
         f"sweep values     : {p['sweep_values']}",
         f"realised events  : {p['n_with_event']} / {p['n_traces']}",
         f"snapshot counts  : {p['snapshot_counts']}",
         f"snapshot strides : {p['snap_strides']}",
         f"signal schema    : {p.get('signal_schema', ['?'])}",
         f"signals ({len(p['signal_keys'])})    : " + ", ".join(p["signal_keys"])]
    if p.get("guarded_pairs_present"):
        L.append(f"dyad-guarded     : {len(p['guarded_pairs_present'])} channels have "
                 "a guarded twin, so the M-7 effect is measurable in-place")
    r = p["subcritical_event_rate"]
    L.append(f"subcritical event rate : {r:.3f}  -> "
             + ("the parameter label is NOT the event label; an alarm before a "
                "subcritical event is a TRUE positive"
                if np.isfinite(r) and r > 0.05 else
                "labels agree; any paired n above the supercritical count cannot exist"))
    if p["all_nan_signals"]:
        L.append(f"ALL-NaN          : {p['all_nan_signals']}  <- these returned a "
                 "degenerate flag on every trajectory; they are not baselines")
    if p["constant_signals"]:
        L.append(f"CONSTANT         : {p['constant_signals']}  <- cannot produce an alarm")
    if p["missing_reported"]:
        L.append(f"NOT PERSISTED    : {p['missing_reported']}  <- the manuscript "
                 "reports a number for these and this cache cannot reproduce it")
    if p["unknown_orientation"]:
        L.append(f"orientation      : unknown for {p['unknown_orientation']} "
                 "(assumed higher=alarm)")
    return "\n".join(L)


# --------------------------------------------------------------------- slate
def load_slate(cache: str | Path, content_hash: str | None = None,
               signals: list[str] | None = None,
               strict_length: bool = True) -> Slate:
    """Build a Slate with every series oriented so larger = more alarming."""
    h, files = _files(cache, content_hash)
    recs = [_read(f) for f in files]

    lens = {int(r["snap_times"].size) for r in recs}
    if len(lens) > 1 and strict_length:
        raise ValueError(
            f"ragged snapshot counts {sorted(lens)} across {len(recs)} traces. "
            "Truncating discards the tail of every long trajectory -- which is "
            "where the events are. Pass strict_length=False only deliberately.")
    T = min(lens)

    strides = {int(np.diff(r["snap_times"])[0])
               for r in recs if r["snap_times"].size > 1}
    warn = None
    if len(strides) != 1:
        warn = (f"snapshot stride is not unique: {sorted(strides)}. Every "
                "..._steps column is unreliable.")
    stride = int(min(strides)) if strides else 1

    keys = signals or sorted(set.intersection(*[set(r["signals"]) for r in recs]))
    raw = {k: np.vstack([r["signals"][k][:T] for r in recs]) for k in keys}
    scores = {k: orient(v, k) for k, v in raw.items()}

    tau, ev, par, sv, sd = [], [], [], [], []
    for r in recs:
        et = int(r["meta"]["event_t"])
        if et < 0:
            tau.append(-1)
        else:
            idx = np.flatnonzero(r["snap_times"][:T] >= et)
            tau.append(int(idx[0]) if idx.size else -1)
        ev.append(et >= 0)
        par.append(bool(r["meta"]["supercritical"]))
        sv.append(float(r["meta"]["sweep_value"]))
        sd.append(int(r["meta"]["seed"]))

    return Slate(scores=scores, raw=raw,
                 tau_star=np.asarray(tau, dtype=int),
                 event_label=np.asarray(ev, dtype=bool),
                 parameter_label=np.asarray(par, dtype=bool),
                 snap_stride=stride,
                 sweep_value=np.asarray(sv, dtype=float),
                 seeds=np.asarray(sd, dtype=int),
                 content_hash=h, stride_warning=warn,
                 meta={"n_traces": len(recs), "truncated_to": T})


