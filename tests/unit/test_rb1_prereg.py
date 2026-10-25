"""Locks on the rb1 pre-registration machinery. Plain asserts, no pytest."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

PREREG = json.loads((ROOT / "prereg" / "rb1.json").read_text())


def test_prereg_is_internally_consistent():
    import adjudicate_rb1 as adj
    fam = PREREG["families"]
    for h in PREREG["hypotheses"]:
        assert h["kind"] in adj.KINDS, h["id"]
        assert {"holds", "fails"} <= set(h["readings"]), h["id"]
        for key in ("ours", "theirs"):
            if isinstance(h.get(key), str):
                assert h[key] in fam, (h["id"], key)
    for exp, design in PREREG["experiments"].items():
        assert design in PREREG["designs"], exp
        assert (ROOT / "experiments" / exp / "run.py").exists(), exp
    ids = [h["id"] for h in PREREG["hypotheses"]]
    assert len(ids) == len(set(ids))


def test_design_diff_catches_a_mismatch():
    from rebuild_rb1 import design_diff
    cfg = ROOT / "experiments" / "E22_assets_scaling" / "config.yaml"
    assert design_diff(cfg, PREREG["designs"]["primary"]) == []
    bad = design_diff(cfg, {**PREREG["designs"]["primary"],
                            "alarm_rule.agent_graph.threshold": 0.5})
    assert len(bad) == 1 and "threshold" in bad[0]
    assert design_diff(Path("/nonexistent.yaml"), {"a": 1})[0].endswith("missing")


def _git(d, *a):
    subprocess.run(["git", *a], cwd=d, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                        "PATH": "/usr/bin:/bin"})


def test_lock_is_written_once_and_detects_edits():
    from rebuild_rb1 import check_lock, write_lock
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _git(d, "init", "-q")
        pr, lock = d / "rb1.json", d / "rb1.lock"
        pr.write_text('{"a": 1}')
        try:
            write_lock(pr, lock, root=d)
        except SystemExit as e:
            assert "commit" in str(e)
        else:
            raise AssertionError("locked an uncommitted pre-registration")
        _git(d, "add", "rb1.json")
        _git(d, "commit", "-qm", "prereg")
        write_lock(pr, lock, root=d)
        assert "not committed" in " ".join(check_lock(pr, lock, root=d))
        _git(d, "add", "rb1.lock")
        _git(d, "commit", "-qm", "lock")
        assert check_lock(pr, lock, root=d) == []
        pr.write_text('{"a": 2}')
        assert any("hash mismatch" in e for e in check_lock(pr, lock, root=d))
        try:
            write_lock(pr, lock, root=d)
        except SystemExit as e:
            assert "already exists" in str(e)
        else:
            raise AssertionError("a second lock was written")


def test_frozen_check():
    from rebuild_rb1 import check_frozen
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "E02").mkdir()
        assert check_frozen(d)
        (d / "E02" / "FROZEN").write_text("x")
        assert check_frozen(d) == []


def test_heldout_frontier_sets_thresholds_on_calibration_only():
    from geomherd_ext.adapter import Slate
    from geomherd_ext.detect import AlarmConfig
    from geomherd_ext.rb1_gate import heldout_frontier
    rng = np.random.default_rng(0)
    n, T = 40, 60
    X = rng.normal(size=(n, T))
    ev = np.arange(n) % 4 == 0
    tau = np.where(ev, 45, -1)
    seeds = np.arange(n)
    calib = seeds % 2 == 0

    def slate(X):
        return Slate(scores={"s": X}, raw={"s": X}, tau_star=tau, event_label=ev,
                     parameter_label=ev, snap_stride=5, seeds=seeds,
                     sweep_value=np.ones(n))
    cfg = AlarmConfig(statistic="cusum", k_sigma=0.5, baseline_w=20)
    a = heldout_frontier(slate(X), cfg, ["s"], [0.1], calib)
    X2 = X.copy()
    # A post-baseline drift on the EVALUATION negatives only. A constant shift
    # would do nothing: the statistic is standardised on each run's own baseline.
    rows = np.flatnonzero((~calib) & (~ev))
    X2[np.ix_(rows, np.arange(25, T))] += 5.0
    b = heldout_frontier(slate(X2), cfg, ["s"], [0.1], calib)
    assert a["threshold"].iloc[0] == b["threshold"].iloc[0]
    assert b["far_realised"].iloc[0] > a["far_realised"].iloc[0]


def test_adjudicator_reads_each_kind():
    import adjudicate_rb1 as adj
    with tempfile.TemporaryDirectory() as d:
        r = Path(d)
        (r / "rb1_gate").mkdir()
        rows = []
        for b in (0.05, 0.1, 0.2, 0.25):
            rows += [{"signal": "density", "budget": b, "censored_mean_lead_steps": 40.0},
                     {"signal": "kappa_bar", "budget": b, "censored_mean_lead_steps": 30.0},
                     {"signal": "sandhu", "budget": b, "censored_mean_lead_steps": 10.0},
                     {"signal": "order_param_win", "budget": b, "censored_mean_lead_steps": 35.0}]
        pd.DataFrame(rows).to_csv(r / "rb1_gate" / "frontier_heldout.csv", index=False)
        for fam, k in (("struct", 4), ("action", 0), ("union", 0)):
            pd.DataFrame({"channel": [f"c{i}" for i in range(7)],
                          "survives": [i < k for i in range(7)]}).to_csv(
                r / "rb1_gate" / f"sufficiency_{fam}.csv", index=False)
        (r / "rb1_gate" / "d1.json").write_text(json.dumps(
            {"available": True, "median_within_trajectory_spearman": 0.97, "abs_auroc_gap": 0.01}))
        (r / "rb1_gate" / "mechanism.json").write_text(json.dumps(
            {"slope": -0.78, "sign_consistency": 0.98}))
        (r / "E21_negative_control").mkdir()
        (r / "E21_negative_control" / "summary.json").write_text(json.dumps({"rows": [
            {"null": "pairing", "signal": "kappa_bar", "auroc_real": 0.92, "auroc_null": 0.90}]}))
        (r / "E06_ablations").mkdir()
        pd.DataFrame([{"variant": "A00_headline", "signal": "kappa_bar", "auroc_score": 0.92},
                      {"variant": "A06_cosine_edges", "signal": "kappa_bar", "auroc_score": 0.92}]
                     ).to_csv(r / "E06_ablations" / "ablations.csv", index=False)
        (r / "E02_lead_time_cws_recall").mkdir()
        pd.DataFrame([{"signal": "kappa_bar", "auroc_pre_event": 0.80},
                      {"signal": "density", "auroc_pre_event": 0.85}]).to_csv(
            r / "E02_lead_time_cws_recall" / "per_method_summary.csv", index=False)
        got = {v["id"]: v["status"] for v in adj.adjudicate(PREREG, r)}
        assert got == {"H1": "holds", "H1b": "not_available", "H2a": "holds",
                       "H2b": "fails", "H2c": "fails", "H3": "fails", "H4": "fails",
                       "H5": "holds", "H6": "holds", "H7": "holds", "H8": "fails"}, got
