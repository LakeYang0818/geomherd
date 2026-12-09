"""Locks on the code fixes made after the AAAI-27 submission audit.

Each test pins one defect that put a wrong or unsupported number into the
submitted paper. Plain asserts, no fixtures, so `scripts/selftest.py` runs them
without pytest.
"""

from __future__ import annotations

import json
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _graph(seed=7, n=18, p=0.45):
    rng = np.random.default_rng(seed)
    W = rng.uniform(0.25, 1, (n, n))
    W = np.triu(W * (rng.random((n, n)) < p), 1)
    return W + W.T


# ---------------------------------------------------------------- curvature
def test_legacy_metric_is_unchanged():
    """d = w stays the default and keeps its numbers (reference from the
    pre-fix code on this exact graph)."""
    from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
    W = _graph()
    K = OllivierRicciCurvature().compute(W)
    v = K[np.triu_indices(W.shape[0], 1)]
    assert abs(np.nanmean(v) - 0.24518292962012722) < 1e-12


def test_metric_consistent_curvature_uses_the_geodesic():
    from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
    W = _graph()
    _, legacy = OllivierRicciCurvature().compute_with_diagnostics(W)
    assert legacy["frac_direct_is_shortest"] < 1.0
    for m in ("hop", "inverse"):
        _, d = OllivierRicciCurvature(metric=m).compute_with_diagnostics(W)
        assert d["frac_direct_is_shortest"] == 1.0, m


# ---------------------------------------------------------------- edges
def test_onehot_cosine_equals_agreement_without_null_action():
    from geomherd.geometry.agent_graph import _agreement_binary, _agreement_cosine
    A = np.random.default_rng(0).choice([-2, -1, 1, 2], size=(100, 30))
    assert np.allclose(_agreement_binary(A), _agreement_cosine(A))


def test_raw_code_cosine_is_not_the_agreement_kernel():
    from geomherd.geometry.agent_graph import _agreement_binary, _agreement_cosine_raw
    A = np.random.default_rng(0).choice([-2, -1, 1, 2], size=(100, 30))
    assert not np.allclose(_agreement_binary(A), _agreement_cosine_raw(A))


# ---------------------------------------------------------------- V_eff
def test_causal_veff_does_not_see_the_future():
    from geomherd.signals.veff import veff_trajectory
    R = np.random.default_rng(1).normal(size=(600, 4))
    R2 = R.copy()
    R2[400:] *= 25.0  # a regime change after t = 400
    a = veff_trajectory(R, 100, 50, causal=True)["veff"]
    b = veff_trajectory(R2, 100, 50, causal=True)["veff"]
    k = int((400 - 100) / 50) + 1  # windows ending at or before t = 400
    assert np.allclose(a[:k], b[:k])
    c = veff_trajectory(R, 100, 50)["veff"]
    d = veff_trajectory(R2, 100, 50)["veff"]
    assert not np.allclose(c[:k], d[:k]), "legacy normalisation is expected to look ahead"


def test_action_veff_and_collision_on_uniform_actions():
    from geomherd.signals.action_marginal import action_marginal_scalars
    from geomherd.signals.veff import veff_actions_trajectory
    A = np.random.default_rng(2).integers(1, 9, size=(400, 200))
    s = action_marginal_scalars(A)
    assert abs(s["act_collision"] - 1 / 8) < 0.01
    v = veff_actions_trajectory(A, 400, 400)["veff"]
    assert abs(v[0] - 8.0) < 0.05


# ---------------------------------------------------------------- baselines
def test_lap_csad_is_the_laplacian_energy_like_measure():
    from geomherd.baselines.implementations import lap_csad_signal
    rng = np.random.default_rng(3)
    common = rng.normal(size=(200, 1))
    R = common + 0.05 * rng.normal(size=(200, 3))  # three strongly correlated assets
    ctx = {"returns": R, "window": 200, "snap_every": 200, "corr_threshold": 0.3}
    W = np.abs(np.corrcoef(R, rowvar=False))
    np.fill_diagonal(W, 0.0)
    L = np.diag(W.sum(axis=1)) - W
    lel = np.sqrt(np.clip(np.linalg.eigvalsh(L), 0, None)).sum()
    # The signal standardises returns before correlating; agreement to 1e-6 is
    # exact up to float rounding on any platform.
    assert abs(lap_csad_signal(ctx)[0] - lel) < 1e-6


def test_legacy_baselines_keep_their_submitted_definitions():
    from geomherd.baselines import get
    assert get("samal_forman").fn.__name__ == "samal_forman_signal"
    assert get("orc_corr_mean").fn.__name__ == "orc_corr_mean_signal"
    assert get("alg_connectivity").fn.__name__ == "alg_connectivity_signal"
    assert get("sandhu").fn.__name__ == "sandhu_signal"


# ---------------------------------------------------------------- scoring
def _rec(signal, event_t, sweep=1.8, seed=0, snap_every=10, start=100):
    st = np.arange(start, start + snap_every * signal.size, snap_every)
    return types.SimpleNamespace(signals={"kappa_bar": signal}, snap_times=st,
                                 event_t=event_t, sweep_value=sweep, seed=seed,
                                 supercritical=sweep > 1.0)


def test_pre_event_score_ignores_post_event_snapshots():
    from geomherd.evaluation.panel import build_panel
    rng = np.random.default_rng(4)
    flat = rng.normal(0, 1, 80)
    jump = flat.copy()
    jump[50:] += 20.0  # moves only after the event at snapshot 50
    ev = 100 + 10 * 50
    p = build_panel([_rec(jump, ev)], ["kappa_bar"], 0.5, 2.0, 10)
    r = p.iloc[0]
    assert r["score"] > 100
    assert r["score_pre"] < 20
    assert int(r["cut_snapshots"]) == 50


def test_pseudo_cut_for_runs_without_an_event_is_deterministic_and_matched():
    from geomherd.evaluation.panel import build_panel
    sig = np.zeros(80)
    recs = [_rec(sig, 100 + 10 * c, seed=i) for i, c in enumerate((30, 40, 50))]
    recs += [_rec(sig, -1, sweep=0.6, seed=10 + i) for i in range(5)]
    a = build_panel(recs, ["kappa_bar"], 0.5, 2.0, 10)
    b = build_panel(recs, ["kappa_bar"], 0.5, 2.0, 10)
    cuts = a[~a.has_event]["cut_snapshots"].astype(int)
    assert set(cuts) <= {30, 40, 50}
    assert list(cuts) == list(b[~b.has_event]["cut_snapshots"].astype(int))


def test_oracle_signal_is_causal():
    from geomherd.pipelines.trajectory import oracle_signals
    m = np.arange(1000, dtype=float)
    o = oracle_signals(m, np.array([100, 200]), 100)
    assert o["order_param"].tolist() == [99.0, 199.0]
    assert o["order_param_win"].tolist() == [49.5, 149.5]


# ---------------------------------------------------------------- negative control
def test_pairing_shuffle_keeps_marginals_and_breaks_synchrony():
    from geomherd.experiments.suite import shuffle_pairing
    from geomherd.geometry.agent_graph import _agreement_binary
    rng = np.random.default_rng(5)
    base = rng.choice([1, 2, 3, 4], size=(300, 1))
    A = np.repeat(base, 20, axis=1)  # every agent identical: perfect synchrony
    S = shuffle_pairing(A, np.random.default_rng(6))
    for j in range(A.shape[1]):
        assert sorted(A[:, j]) == sorted(S[:, j])
    assert _agreement_binary(S).sum() < 0.6 * _agreement_binary(A).sum()


# ---------------------------------------------------------------- run records
def test_missing_config_is_refused():
    from geomherd.experiments.common import load_config
    args = types.SimpleNamespace(config=None, smoke=False, allow_default_config=False)
    try:
        load_config(args, "/nonexistent/config.yaml")
    except SystemExit as e:
        assert "config not found" in str(e)
    else:
        raise AssertionError("a missing config.yaml must not fall back silently")


def test_frozen_results_are_not_overwritten():
    from geomherd.experiments.common import write_run_record
    from geomherd.pipelines import ExperimentConfig
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "E02").mkdir()
        (Path(d) / "E02" / "FROZEN").write_text("backs a submitted number")
        try:
            write_run_record(ExperimentConfig(), "E02", d)
        except SystemExit:
            pass
        else:
            raise AssertionError("a FROZEN results directory was overwritten")


# ---------------------------------------------------------------- macros
def _emit(results: Path, auto: Path, *extra):
    import subprocess
    import sys
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "emit_paper_macros.py"),
                           "--results", str(results), "--auto", str(auto), *extra],
                          capture_output=True, text=True, cwd=str(ROOT))


def _fake_results(root: Path, lead_reportable: bool):
    e09 = {"summaries": [{"signal": "beta_minus", "median_lead": 453.0, "recall": 0.01}],
           "discrimination": [{"signal": "beta_minus", "auroc_score": 0.267,
                               "auroc_ci": [0.2, 0.33]}]}
    e02 = {"n_trajectories": 400, "n_supercritical": 240, "n_events": 214,
           "per_method": [{"signal": "kappa_bar", "median_lead": 213.0, "lead_ci_lo": 179,
                           "lead_ci_hi": 247, "recall": 0.87, "far": 0.91,
                           "auroc_score": 0.921, "auroc_ci_lo": 0.89, "auroc_ci_hi": 0.95,
                           "lead_reportable": lead_reportable}],
           "paired_vs_baselines": []}
    for name, obj in (("E09_beta_minus_contagion", e09), ("E02_lead_time_cws_recall", e02)):
        (root / name).mkdir(parents=True)
        (root / name / "summary.json").write_text(json.dumps(obj))


def test_macro_emitter_never_flips_an_auroc():
    with tempfile.TemporaryDirectory() as d:
        res, auto = Path(d) / "results", Path(d) / "auto"
        _fake_results(res, lead_reportable=True)
        r = _emit(res, auto)
        assert r.returncode == 0, r.stderr
        tex = (auto / "beta_minus_macros.tex").read_text()
        assert "\\newcommand{\\betaMinusAUROC}{0.267}" in tex
        assert "0.733" not in tex


def test_unreportable_lead_is_not_emitted():
    with tempfile.TemporaryDirectory() as d:
        res, auto = Path(d) / "results", Path(d) / "auto"
        _fake_results(res, lead_reportable=False)
        r = _emit(res, auto)
        assert r.returncode == 0, r.stderr
        tex = (auto / "headline_recall_macros.tex").read_text()
        assert "\\newcommand{\\leadKappaBarLoose}{n/a}" in tex


def test_stale_macros_are_detected():
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as d:
        res, auto = Path(d) / "results", Path(d) / "auto"
        _fake_results(res, lead_reportable=True)
        assert _emit(res, auto).returncode == 0
        chk = [sys.executable, str(ROOT / "scripts" / "check_macros_fresh.py"),
               "--auto", str(auto), "--results", str(res)]
        assert subprocess.run(chk, capture_output=True).returncode == 0
        p = res / "E02_lead_time_cws_recall" / "summary.json"
        p.write_text(p.read_text().replace("213.0", "165.0"))
        assert subprocess.run(chk, capture_output=True).returncode == 1
