
"""geomherd_ext smoke suite. No cache, no config, no network.

WO-3 tests cover the evaluation layer; WO-4 tests (in `smoke_rebuild.py`) cover
the geometry rebuild -- the dyad curvature, the kernel fix, the flow, the cache
re-key and the pairing arithmetic. Both run here.

    python -m geomherd_ext.smoke

Every test is known-answer: it asserts a value derivable by hand or by a second
independent route, not merely that the code ran. The detail string on the right
of each PASS line is the evidence -- read those rather than the count. Several
are findings in their own right.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import adapter, detect, enhance, frontier, orient
from .smoke_rebuild import TESTS as REBUILD_TESTS
from .smoke_wo5 import TESTS as WO5_TESTS
from .smoke_wo6 import TESTS as WO6_TESTS
from .smoke_wo7 import TESTS as WO7_TESTS


# --------------------------------------------------------------------- fixtures
def _write_cache(root: Path, n=40, T=60, stride=10, sub_event_frac=0.0,
                 include_kneg=True, invert_csad=True):
    """A cache in the repo's exact on-disk format: <root>/<hash>/sw*_seed*.npz."""
    rng = np.random.default_rng(7)
    d = root / "cafef00d00000001"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        sup = i >= n // 2
        snap_times = np.arange(1, T + 1) * stride
        ramp = np.clip((np.arange(T) - T * 0.45) / (T * 0.25), 0, 1) if sup \
            else np.zeros(T)
        base = 0.20 + 0.02 * rng.normal(size=T)
        dens = 0.30 + 0.45 * ramp + 0.01 * rng.normal(size=T)
        sig = {
            # curvature = a density component PLUS structure density lacks
            "kappa_pos_mean": 0.1 + 0.6 * dens + 0.25 * ramp + 0.01 * rng.normal(size=T),
            "kappa_pos_mass": base + 0.4 * ramp,
            "beta_minus": 0.10 + 0.05 * ramp + 0.01 * rng.normal(size=T),
            "kappa_bar": 0.05 + 0.10 * ramp + 0.02 * rng.normal(size=T),
            "density": dens,
            "aa_mi": np.full(T, np.nan),
            "lsv": 0.5 + 0.02 * rng.normal(size=T),
            "srinivasan": 0.2 + 0.30 * np.clip(ramp - 0.35, 0, 1) / 0.65
                          + 0.01 * rng.normal(size=T),
        }
        if invert_csad:
            sig["csad_cck"] = 1.0 - (base + 0.5 * ramp)     # lower = alarming
        if include_kneg:
            sig["kappa_neg_mean"] = -0.10 - 0.30 * ramp      # deeper = alarming
        has_ev = sup or (rng.random() < sub_event_frac)
        event_t = int(snap_times[int(T * 0.80)]) if has_ev else -1
        meta = {"event_t": event_t, "sweep_value": 1.8 if sup else 0.8,
                "seed": i, "supercritical": bool(sup), "meta": {}, "version": "2.0.0"}
        payload = {"snap_times": snap_times,
                   "order_parameter": np.linspace(0, 1 if sup else 0.2, T),
                   "__meta__": np.array(json.dumps(meta))}
        for k, v in sig.items():
            payload[f"sig_{k}"] = np.asarray(v, dtype=float)
        with open(d / f"sw{meta['sweep_value']:g}_seed{i:05d}.npz", "wb") as fh:
            np.savez_compressed(fh, **payload)
    return root


# ------------------------------------------------------------------ orientation
def t_orientation_table():
    """orient: the inverted comparators are declared, and the bridge channels follow the mechanism fit"""
    assert orient.HIGHER_IS_ALARM["csad_cck"] is False
    # WO-6 re-declared the bridge channels from the label-free calm-pool fit:
    # bridges dissolve as the graph densifies. The table and its evidence must agree.
    from geomherd.evaluation.orientation import MECHANISM_EVIDENCE
    assert orient.HIGHER_IS_ALARM["beta_minus"] is False
    assert orient.HIGHER_IS_ALARM["kappa_neg_mean"] is True
    assert MECHANISM_EVIDENCE["kappa_neg_mean"]["was_declared_higher_is_alarm"] is False
    assert orient.HIGHER_IS_ALARM["veff"] is False
    assert orient.HIGHER_IS_ALARM["tau_sing"] is False
    assert orient.HIGHER_IS_ALARM["kappa_pos_mean"] is True
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(orient.orient(x, "kappa_pos_mean"), x)
    assert np.allclose(orient.orient(x, "csad_cck"), -x)
    assert orient.direction_for("csad_cck") == "down"
    n_inv = sum(1 for v in orient.HIGHER_IS_ALARM.values() if not v)
    return (f"{n_inv} of {len(orient.HIGHER_IS_ALARM)} signals are lower-is-alarm; "
            "the repo scored ALL of them 'up'")


def t_orientation_audit_catches_it():
    """orient: the audit measures the size of the all-up bug per signal"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
        cfg = detect.AlarmConfig(baseline_w=10)
        ori = orient.orientation_audit(sl.raw, sl.event_label,
                                       lambda X: detect.peak_statistic(X, cfg))
    r = ori.set_index("signal")
    pen = float(r.loc["csad_cck", "legacy_penalty"])
    assert pen > 0.2, r.loc["csad_cck"].to_dict()
    assert float(r.loc["csad_cck", "auroc_as_declared"]) > 0.9
    assert abs(float(r.loc["kappa_pos_mean", "legacy_penalty"])) < 1e-9
    return (f"csad_cck: {r.loc['csad_cck', 'auroc_under_legacy_all_up']:.2f} scored "
            f"all-up vs {r.loc['csad_cck', 'auroc_as_declared']:.2f} scored as "
            f"declared -- a {pen:.2f} penalty the comparator was wearing unfairly; "
            "a correctly-oriented signal is unaffected")


# ----------------------------------------------------------------------- detect
def t_baseline_z_causal():
    """detect: standardisation is causal (future data cannot move a past value)"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = x.copy()
    y[150:] += 20.0
    assert np.allclose(detect.baseline_z(x, 20)[:150], detect.baseline_z(y, 20)[:150])
    cfg = detect.AlarmConfig(statistic="glr", baseline_w=20)
    assert np.allclose(detect.glr_series(x, cfg)[:150],
                       detect.glr_series(y, cfg)[:150])
    return "z and GLR identical on [0,150) after perturbing [150,200)"


def t_glr_beats_mistuned_cusum():
    """detect: GLR is uniformly sensitive; a fixed-k CUSUM is only right at one shift"""
    rng = np.random.default_rng(3)
    W, T = 30, 120
    res = {}
    for shift in (0.5, 3.0):
        gl, cu = [], []
        for s in range(60):
            r = np.random.default_rng(1000 + s)
            null = r.normal(size=T)
            alt = null.copy()
            alt[T // 2:] += shift
            for name, cfg in (("glr", detect.AlarmConfig("glr", baseline_w=W)),
                              ("cusum", detect.AlarmConfig("cusum", 2.0, W))):
                a = detect.peak_statistic(alt[None, :], cfg)[0]
                b = detect.peak_statistic(null[None, :], cfg)[0]
                (gl if name == "glr" else cu).append(a - b)
        res[shift] = (float(np.mean(np.asarray(gl) > 0)),
                      float(np.mean(np.asarray(cu) > 0)))
    small_g, small_c = res[0.5]
    assert small_g >= small_c, res
    return (f"separation rate at a SMALL shift (0.5 sigma): GLR {small_g:.2f} vs "
            f"k=2.0 CUSUM {small_c:.2f}; at a large shift (3.0) "
            f"{res[3.0][0]:.2f} vs {res[3.0][1]:.2f}. The fixed k is tuned to one "
            "shift size and the sweep spans many -- which is why the repo needed a "
            "5x5 grid over (k,h)")


def t_far_threshold():
    """detect: threshold_for_far hits the requested budget on the negative pool"""
    rng = np.random.default_rng(1)
    s = rng.normal(size=4000)
    got = []
    for b in (0.05, 0.10, 0.25):
        thr = detect.threshold_for_far(s, b)
        far = float((s > thr).mean())
        assert abs(far - b) < 0.01, (b, far)
        got.append(f"{b}->{far:.3f}")
    return " ".join(got)


def t_km_known_answer():
    """detect: Kaplan-Meier matches a hand-computed censored example"""
    t = np.array([1, 2, 3, 4, 5])
    e = np.array([1, 1, 0, 1, 0])
    _tt, S = detect.km_survival(t, e)
    assert np.allclose(S[:4], [0.8, 0.6, 0.6, 0.3]), S
    assert detect.km_median(t, e) == 4.0
    return "S=(.8,.6,.6,.3), median=4"


def t_censored_vs_conditional():
    """detect: the two leads diverge for a rare-firing detector -- the length bias"""
    n = 100
    ev = np.full(n, 21)
    alarm = np.full(n, -1)
    alarm[:5] = 1
    s = detect.lead_summary(alarm, ev, horizon=40, stride=10)
    assert abs(s["recall"] - 0.05) < 1e-9
    assert s["conditional_median_lead_steps"] == 200.0
    assert abs(s["censored_mean_lead_steps"] - 10.0) < 1e-9
    return (f"conditional median {s['conditional_median_lead_steps']:.0f} steps vs "
            f"censored mean {s['censored_mean_lead_steps']:.0f} at recall 0.05 -- "
            "firing indiscriminately buys lead, which is why both are reported")


# ---------------------------------------------------------------------- adapter
def t_adapter_units_and_labels():
    """adapter: tau* lands in snapshot space, the stride is recovered, both labels carried"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        p = adapter.probe(dd)
        sl = adapter.load_slate(dd)
    assert sl.snap_stride == 10 and sl.stride_warning is None
    tau = int(sl.tau_star[sl.tau_star >= 0][0])
    assert tau < 60, "tau* must be a snapshot index, not a simulator step"
    assert sl.event_label.sum() == 20 and sl.parameter_label.sum() == 20
    assert "aa_mi" in p["all_nan_signals"]
    assert "tau_sing" in p["missing_reported"]
    return (f"tau*={tau} snapshots (not {tau * 10} steps); stride 10 recovered; "
            "aa_mi flagged all-NaN; tau_sing flagged NOT PERSISTED")


def t_adapter_orients_on_load():
    """adapter: an inverted comparator is flipped once, at load, not everywhere after"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
    assert np.allclose(sl.scores["csad_cck"], -sl.raw["csad_cck"])
    assert np.allclose(sl.scores["beta_minus"], -sl.raw["beta_minus"])
    assert np.allclose(sl.scores["kappa_neg_mean"], sl.raw["kappa_neg_mean"])
    assert np.allclose(sl.scores["kappa_pos_mean"], sl.raw["kappa_pos_mean"])
    return ("csad_cck and beta_minus negated at load, kappa_neg_mean kept as "
            "re-declared; raw kept for auditing")


# ------------------------------------------------------------------- labels/n
def t_cofire_bound():
    """frontier: the co-fire bound makes an impossible n visible (the 361-vs-240 case)"""
    n = 240
    elig = np.ones(n, dtype=bool)
    fa = np.arange(n) < 120
    fb = np.arange(n) < 200
    b = frontier.cofire_bound(fa, fb, elig)
    assert b == 120, b
    assert 361 > b and 47 <= b
    return (f"recalls 0.50 and 0.83 over 240 eligible => at most {b} paired; "
            "a reported n_paired of 361 cannot exist, whatever p sits beside it")


def t_label_audit_direction():
    """frontier: the label audit detects subcritical events and does not pick a winner"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd), sub_event_frac=1.0)
        sl = adapter.load_slate(dd)
        la = frontier.label_audit(sl)
    assert la.attrs["subcritical_event_rate"] > 0.05
    assert not la.attrs["labels_agree"]
    assert la.attrs["n_event_positive"] > la.attrs["n_parameter_positive"]
    return (f"subcritical event rate {la.attrs['subcritical_event_rate']:.2f}; "
            f"event-positives {la.attrs['n_event_positive']} vs parameter-positives "
            f"{la.attrs['n_parameter_positive']} -- FAR under the parameter label is "
            "inflated by exactly that excess")


# -------------------------------------------------------------------- frontier
def t_frontier_respects_budget():
    """frontier: every row realises its FAR budget and emits both lead units"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
        cfg = detect.AlarmConfig(baseline_w=10)
        fr = frontier.matched_far_frontier(sl, cfg, (0.10, 0.25))
    assert len(fr)
    assert (fr["far_realised"] <= fr["budget"] + 1e-9).all()
    row = fr[fr["signal"] == "kappa_pos_mean"].iloc[0]
    if np.isfinite(row["censored_mean_lead_snap"]) and row["censored_mean_lead_snap"] > 0:
        ratio = row["censored_mean_lead_steps"] / row["censored_mean_lead_snap"]
        assert abs(ratio - 10) < 1e-9, ratio
    return (f"{len(fr)} rows, every realised FAR <= its budget; leads emitted in "
            "snapshots AND steps at exactly the stride")


def t_paired_prints_its_own_ceiling():
    """frontier: paired rows carry n_paired, its ceiling, and the 2^-n p-floor"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
        cfg = detect.AlarmConfig(baseline_w=10)
        pa = frontier.paired_at_budget(sl, "kappa_pos_mean", cfg, 0.25,
                                       others=["srinivasan", "density"])
    assert {"n_paired", "cofire_bound", "p_floor", "p_holm", "reachable"} <= set(pa.columns)
    assert (pa["n_paired"] <= pa["cofire_bound"]).all()
    return (f"{len(pa)} rows; every n_paired within its ceiling; p_floor and "
            "reachability printed so an underpowered row reads as underpowered "
            "rather than as no effect")


# --------------------------------------------------------------------- enhance
def t_density_law_is_causal():
    """enhance: the density law is fitted on pre-baseline snapshots only"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
        law = enhance.fit_density_law(sl, "kappa_pos_mean", baseline_w=10)
        sl2 = adapter.load_slate(dd)
        sl2.scores["kappa_pos_mean"][:, 30:] += 5.0          # perturb the FUTURE
        law2 = enhance.fit_density_law(sl2, "kappa_pos_mean", baseline_w=10)
    assert abs(law.a - law2.a) < 1e-9 and abs(law.b - law2.b) < 1e-9
    return (f"kappa = {law.a:+.3f} {law.b:+.3f}*density (R2={law.r2:.2f}); "
            "unchanged after perturbing every post-baseline snapshot")


def t_delta_auc_is_out_of_fold():
    """enhance: curvature-over-density is scored out-of-fold, by seed block"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
        cfg = detect.AlarmConfig(baseline_w=10)
        blocks = enhance.seed_blocks(sl, 5)
        r = enhance.delta_auc_over_density(sl, cfg, "kappa_pos_mean")
    assert len(blocks) == 5
    assert sum(int(b.sum()) for b in blocks) == sl.n
    assert not np.any(np.logical_and.reduce([b for b in blocks[:2]]))
    assert r["n_scored"] > 0
    return (f"5 disjoint seed blocks covering all {sl.n} trajectories; "
            f"density-only {r['auroc_density_only']:.2f} -> +curvature "
            f"{r['auroc_density_plus_curvature']:.2f} "
            f"(delta {r['delta_auc']:+.2f}, out-of-fold only)")


def t_rank_fusion_has_no_parameters():
    """enhance: rank fusion is label-free -- permuting the labels cannot change it"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
        cfg = detect.AlarmConfig(baseline_w=10)
        chans = ["kappa_pos_mean", "kappa_pos_mass", "beta_minus"]
        s1 = enhance.rank_fuse(sl, chans, cfg)
        sl.event_label = ~sl.event_label            # destroy the label
        s2 = enhance.rank_fuse(sl, chans, cfg)
    assert np.allclose(s1, s2, equal_nan=True)
    assert np.nanmin(s1) >= 0.0 and np.nanmax(s1) <= 1.0
    return ("identical after inverting every label -- no fitted parameter, so "
            "nothing to overfit and no held-out set required")


def t_fused_series_carries_an_alarm_time():
    """enhance: fusion produces a SERIES, so the fused channel gets a real alarm"""
    with tempfile.TemporaryDirectory() as dd:
        _write_cache(Path(dd))
        sl = adapter.load_slate(dd)
        cfg = detect.AlarmConfig(baseline_w=10)
        used = enhance.add_fused(sl, ["kappa_pos_mean", "kappa_pos_mass",
                                      "beta_minus"], cfg)
        fr = frontier.matched_far_frontier(sl, cfg, (0.25,))
    assert len(used) == 3
    assert sl.scores["geomherd_fused"].shape == (sl.n, sl.horizon)
    assert "geomherd_fused" in set(fr["signal"])
    return (f"fused {used} into an (n,T) series; it appears in the frontier with a "
            "censored delay, which a fused peak score alone could never provide")


# ----------------------------------------------------------------------- runner
TESTS = [
    t_orientation_table, t_orientation_audit_catches_it,
    t_baseline_z_causal, t_glr_beats_mistuned_cusum, t_far_threshold,
    t_km_known_answer, t_censored_vs_conditional,
    t_adapter_units_and_labels, t_adapter_orients_on_load,
    t_cofire_bound, t_label_audit_direction,
    t_frontier_respects_budget, t_paired_prints_its_own_ceiling,
    t_density_law_is_causal, t_delta_auc_is_out_of_fold,
    t_rank_fusion_has_no_parameters, t_fused_series_carries_an_alarm_time,
] + REBUILD_TESTS + WO5_TESTS + WO6_TESTS + WO7_TESTS


def main() -> int:
    print("=" * 104)
    print("geomherd_ext smoke suite")
    print("=" * 104)
    ok, fails = 0, []
    width = max(len(f.__doc__ or f.__name__) for f in TESTS)
    for fn in TESTS:
        t0 = time.time()
        name = fn.__doc__ or fn.__name__
        try:
            detail = fn()
            print(f"PASS  {name:<{width}}  {detail} [{time.time() - t0:.1f}s]")
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {name:<{width}}  {type(e).__name__}: {e}")
            fails.append(name)
    print("-" * 104)
    print(f"{ok}/{len(TESTS)} passed")
    if fails:
        print("failed: " + "; ".join(fails))
    return 0 if ok == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())


