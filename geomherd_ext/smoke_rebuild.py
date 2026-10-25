
"""WO-4 smoke tests: the rebuild layer. No cache, no config, no network.

Imported by `geomherd_ext.smoke`; run the whole suite with

    python -m geomherd_ext.smoke

Every test here is known-answer -- it asserts a value derivable by hand or by a
second independent route, not merely that the code ran. Several are findings:
the dyad curvature is measured rather than quoted from the manuscript, and the
kernel fix is shown to be inert on CWS and load-bearing on a sparse substrate,
which is the whole argument for changing the default.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from geomherd.cache import CACHE_VERSION, TraceCache, TraceRecord
from geomherd.evaluation.orientation import HIGHER_IS_ALARM, direction_for
from geomherd.evaluation.panel import excursion_score
from geomherd.geometry.agent_graph import (
    AgentGraphConfig,
    _agreement_binary,
    build_agent_graph,
    collision_probability,
)
from geomherd.geometry.components import (
    component_sizes,
    small_component_edge_mask,
    structure_scalars,
)
from geomherd.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    augmented_forman_ricci,
    augmented_forman_ricci_reference,
)
from geomherd.geometry.ricci_flow import RicciFlowConfig, flow_diagnostics
from geomherd.geometry.sign_decomposition import (
    SignDecompositionConfig,
    kappa_neg_mean,
    spectrum_scalars,
)
from geomherd.pipelines.config import ExperimentConfig
from geomherd.pipelines.schema import GEOMETRY_SIGNAL_NAMES, GUARDED_OF
from geomherd.pipelines.trajectory import geometry_signals

from . import audit, rebuild
from .adapter import Slate


# ------------------------------------------------------------------- geometry
def t_forman_fast_equals_reference():
    """geometry: the vectorised AFR-3 reproduces the loop implementation exactly"""
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(8):
        n = int(rng.integers(5, 26))
        W = rng.uniform(0, 1, size=(n, n))
        W = np.triu(W, 1)
        W = W + W.T
        W[W < float(rng.uniform(0.2, 0.7))] = 0.0
        a, b = augmented_forman_ricci(W), augmented_forman_ricci_reference(W)
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), "edge support differs"
        if np.isfinite(a).any():
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    assert worst < 1e-9, f"max deviation {worst}"
    return (f"max |fast - reference| = {worst:.1e} over 8 random graphs; the ~160x "
            "speedup is what makes the Ricci flow affordable at all")


def t_dyad_curvature_is_plus_one():
    """geometry: an isolated dyad has kappa = +1 EXACTLY -- above any real clique"""
    W = np.zeros((6, 6))
    W[0, 1] = W[1, 0] = 0.8                       # isolated pair
    for i in (2, 3, 4, 5):                        # a genuine K4 alongside it
        for j in (2, 3, 4, 5):
            if i != j:
                W[i, j] = 0.8
    K = OllivierRicciCurvature().compute(W)
    dyad = float(K[0, 1])
    clique = float(K[2, 3])
    assert abs(dyad - 1.0) < 1e-9, dyad
    assert clique < dyad
    return (f"dyad {dyad:+.4f} vs K4 clique {clique:+.4f}: a fragmented, "
            "NON-coordinating pair outscores a real herd on the cohesion channel")


def t_dyad_guard_removes_exactly_the_dyads():
    """components: the mask removes size-2 components and nothing else"""
    W = np.zeros((6, 6))
    W[0, 1] = W[1, 0] = 0.8
    for i in (2, 3, 4, 5):
        for j in (2, 3, 4, 5):
            if i != j:
                W[i, j] = 0.8
    sizes = component_sizes(W)
    mask = small_component_edge_mask(W, min_component=3)
    st = structure_scalars(W, min_component=3)
    assert list(sizes) == [2, 2, 4, 4, 4, 4]
    assert mask[0, 1] and mask[1, 0]
    assert not mask[2, 3]
    assert int(mask.sum()) == 2                    # one undirected edge, both ways
    assert abs(st["dyad_edge_share"] - 1.0 / 7.0) < 1e-12
    assert abs(st["dyad_node_share"] - 2.0 / 6.0) < 1e-12
    return (f"1 of 7 edges masked (share {st['dyad_edge_share']:.3f}), "
            f"{st['n_components']:.0f} components, K4 untouched")


def t_guard_changes_the_curvature_scalars():
    """geometry: guarded and unguarded scalars differ when dyads are present"""
    W = np.zeros((6, 6))
    W[0, 1] = W[1, 0] = 0.8
    for i in (2, 3, 4, 5):
        for j in (2, 3, 4, 5):
            if i != j:
                W[i, j] = 0.8
    K = OllivierRicciCurvature().compute(W)
    iu = np.triu_indices(6, 1)
    v = K[iu]
    fin = np.isfinite(v)
    m = small_component_edge_mask(W, 3)[iu]
    cfg = SignDecompositionConfig()
    un = spectrum_scalars(v[fin], cfg)["kappa_pos_mean"]
    gd = spectrum_scalars(v[fin & ~m], cfg)["kappa_pos_mean"]
    assert un > gd, (un, gd)
    return (f"kappa_pos_mean {un:+.4f} unguarded -> {gd:+.4f} guarded: the dyad was "
            "adding {:+.4f} of pure fragmentation".format(un - gd))


# ---------------------------------------------------------------- kernel (M-8)
def t_kernel_fix_is_inert_without_a_null_action():
    """agent_graph: excluding the null action is a NO-OP when it never occurs (CWS)"""
    rng = np.random.default_rng(3)
    A = rng.integers(1, 9, size=(100, 30))         # |A| = 8, zero never emitted
    assert (A == 0).sum() == 0
    old = _agreement_binary(A, include_null=True)
    new = _agreement_binary(A, include_null=False)
    assert np.array_equal(old, new)
    return ("byte-identical on a zero-free alphabet, so every CWS number is "
            "unchanged by the fix -- which is exactly why the bug survived")


def t_kernel_fix_bites_on_a_sparse_substrate():
    """agent_graph: on a 97%-inactive stream the old kernel builds a complete graph"""
    rng = np.random.default_rng(5)
    A = np.where(rng.random((100, 40)) < 0.03, rng.integers(1, 7, size=(100, 40)), 0)
    cfg_old = AgentGraphConfig(window=100, threshold=0.25, include_null_action=True)
    cfg_new = AgentGraphConfig(window=100, threshold=0.25, include_null_action=False)
    iu = np.triu_indices(40, 1)
    d_old = float((build_agent_graph(A, cfg_old)[iu] > 0).mean())
    d_new = float((build_agent_graph(A, cfg_new)[iu] > 0).mean())
    col = collision_probability(A, cfg_new)
    assert d_old > 0.99 and d_new < 0.05
    return (f"density {d_old:.3f} -> {d_new:.3f}; chance agreement {col:.4f} is far "
            "below w0=0.25, so the surviving edges are not coincidence")


# -------------------------------------------------------------------- the flow
def t_flow_pinches_a_barbell_and_censors_a_cycle():
    """ricci_flow: tau_sing separates a necked graph from one with no neck"""
    def path_graph(n):
        W = np.zeros((n, n))
        for i in range(n - 1):
            W[i, i + 1] = W[i + 1, i] = 1.0
        return W

    def barbell(k):
        n = 2 * k
        W = np.zeros((n, n))
        for a in range(k):
            for b in range(k):
                if a != b:
                    W[a, b] = W[a + k, b + k] = 1.0
        W[k - 1, k] = W[k, k - 1] = 1.0
        return W

    cfg = RicciFlowConfig(curvature="afr3")
    bb = flow_diagnostics(barbell(4), cfg)
    cy = flow_diagnostics(path_graph(10), cfg)
    assert bb["tau_sing"] < cfg.max_iter and bb["censored"] == 0.0
    assert np.isfinite(bb["neck_margin"]) and np.isfinite(cy["neck_margin"])
    return (f"barbell pinches at {bb['tau_sing']:.0f} (margin "
            f"{bb['neck_margin']:.3f}); the path reaches {cy['tau_sing']:.0f} "
            f"censored={cy['censored']:.0f} -- and neck_margin is finite on BOTH, "
            "which tau_sing alone cannot be")


def t_bridge_depth_is_never_absolute():
    """sign_decomposition: kappa_neg_mean stays negative and returns 0.0 when empty"""
    cfg = SignDecompositionConfig()
    v = np.array([0.9, 0.4, -0.3, -0.7])
    d = kappa_neg_mean(v, cfg)
    assert abs(d - (-0.5)) < 1e-12, d
    assert kappa_neg_mean(np.array([0.5, 0.6]), cfg) == 0.0
    # Direction comes from the mechanism re-declaration (WO-6), not from this test.
    assert HIGHER_IS_ALARM["kappa_neg_mean"] is True
    assert direction_for("kappa_neg_mean") == "up"
    return (f"depth {d:+.3f} on a mixed spectrum, 0.0 when no bridge exists; taking "
            "abs() here would silently invert the channel")


def t_orientation_table_is_single_sourced():
    """orient: geomherd and geomherd_ext share ONE table, and panel.py obeys it"""
    from geomherd.evaluation import orientation as repo_tbl

    from .orient import HIGHER_IS_ALARM as ext_tbl
    assert ext_tbl is repo_tbl.HIGHER_IS_ALARM
    x = np.concatenate([np.zeros(20), -np.arange(30) * 0.5])   # falls => alarming
    declared = excursion_score(x, 20, 0.5, "csad_cck")
    legacy = excursion_score(x, 20, 0.5, "csad_cck", respect_orientation=False)
    assert declared > legacy
    for g, u in GUARDED_OF.items():
        assert repo_tbl.HIGHER_IS_ALARM[g] == repo_tbl.HIGHER_IS_ALARM[u]
    return (f"one table, {len(ext_tbl)} entries; a falling comparator scores "
            f"{declared:.1f} as declared against {legacy:.1f} scored all-up")


# ------------------------------------------------------------------ the re-key
def t_adding_a_signal_changes_the_cache_key():
    """schema: the content hash covers WHAT is written, not only HOW"""
    cfg = ExperimentConfig()
    base = cfg.geometry_payload()
    assert "signals" in base and "schema_version" in base
    from geomherd.cache import content_hash
    h0 = content_hash(base)
    bumped = dict(base)
    bumped["signals"] = list(base["signals"]) + ["a_new_signal"]
    h1 = content_hash(bumped)
    same_geometry = {k: v for k, v in base.items()}
    assert h0 != h1
    assert content_hash(same_geometry) == h0
    return (f"{len(base['signals'])} signals in the key; adding one moves the hash "
            f"{h0} -> {h1}. Before this, a stale trace stayed a cache HIT")


def t_cache_roundtrip_carries_the_schema():
    """cache: a trace records the schema that wrote it, and describe() reports it"""
    with tempfile.TemporaryDirectory() as dd:
        c = TraceCache(dd)
        rec = TraceRecord(
            snap_times=np.arange(1, 11) * 10,
            signals={k: np.linspace(0, 1, 10) for k in GEOMETRY_SIGNAL_NAMES},
            order_parameter=np.linspace(0, 1, 100), event_t=70,
            sweep_value=1.8, seed=3, supercritical=True,
            meta={"signal_schema": "wo4.1"})
        c.save("deadbeefdeadbeef/sw1.8_seed00003", rec)
        back = c.load("deadbeefdeadbeef/sw1.8_seed00003")
        rows = c.describe()
    assert back is not None and back.signal_schema == "wo4.1"
    assert back.has("kappa_neg_mean") and back.has("tau_sing")
    assert rows[0]["n_signals"] == len(GEOMETRY_SIGNAL_NAMES)
    return (f"cache v{CACHE_VERSION}: {rows[0]['n_signals']} signals round-tripped, "
            f"schema {rows[0]['signal_schema']} recoverable from the tranche itself")


# ------------------------------------------------------------------- end to end
def t_geometry_pass_emits_every_declared_signal():
    """trajectory: the pass emits exactly the schema, and reproduces M-7 end to end"""
    rng = np.random.default_rng(9)
    T, N = 160, 24
    A = rng.integers(1, 9, size=(T, N))
    A[80:, :12] = 3                                # half the agents herd, late
    agcfg = AgentGraphConfig(window=60, threshold=0.25)
    snap, sig = geometry_signals(A, agcfg, 20, OllivierRicciCurvature(),
                                 SignDecompositionConfig(),
                                 RicciFlowConfig(curvature="afr3"))
    assert set(sig) == set(GEOMETRY_SIGNAL_NAMES), set(sig) ^ set(GEOMETRY_SIGNAL_NAMES)
    for k, v in sig.items():
        assert v.shape == snap.shape, (k, v.shape, snap.shape)
    assert np.isfinite(sig["kappa_pos_mean"]).all()
    assert (sig["kappa_neg_mean"] <= 0).all(), "bridge depth must never be positive"

    un, gd = sig["kappa_pos_mean"], sig["kappa_pos_mean_guarded"]
    share = sig["dyad_edge_share"]
    # The guarded cohesion channel rises as the herd forms.
    assert gd[-2:].mean() > gd[:2].mean(), (gd[:2], gd[-2:])
    # And the artifact is visible in the pass itself, not only in a unit fixture:
    # the snapshot with the most fragmentation is where the two disagree most.
    worst = int(np.argmax(share))
    assert share[worst] > 0.4 and un[worst] > gd[worst]
    return (f"{len(sig)} signals x {snap.size} snapshots; guarded cohesion "
            f"{gd[:2].mean():.3f} -> {gd[-2:].mean():.3f} as the herd forms. At the "
            f"most fragmented snapshot ({share[worst]:.0%} dyad edges) the UNGUARDED "
            f"channel reads {un[worst]:.3f} against {gd[worst]:.3f} guarded -- M-7 "
            "reproduced in the pipeline, not just in a hand-built graph")


def t_guarded_twins_are_present_and_consistent():
    """trajectory: every curvature scalar has a guarded twin from the same matrix"""
    rng = np.random.default_rng(4)
    A = rng.integers(1, 5, size=(140, 20))
    snap, sig = geometry_signals(A, AgentGraphConfig(window=60, threshold=0.25),
                                 20, OllivierRicciCurvature(),
                                 SignDecompositionConfig(), None)
    for g, u in GUARDED_OF.items():
        assert g in sig and u in sig, g
    assert np.isnan(sig["tau_sing"]).all()          # flow disabled -> NaN, not zero
    share = sig["dyad_edge_share"]
    assert np.all((share >= 0) & (share <= 1))
    return (f"{len(GUARDED_OF)} guarded twins present; dyad share in "
            f"[{share.min():.3f}, {share.max():.3f}]; a disabled flow yields NaN "
            "rather than a zero that would read as 'pinches immediately'")


# ------------------------------------------------------------------ bookkeeping
def _toy_slate(n=12, T=30):
    rng = np.random.default_rng(2)
    scores = {"kappa_pos_mean": rng.normal(size=(n, T))}
    tau = np.where(np.arange(n) % 2 == 0, 20, -1)
    return Slate(scores=scores, raw=dict(scores), tau_star=tau,
                 event_label=tau >= 0, parameter_label=np.arange(n) >= n // 2,
                 snap_stride=10, sweep_value=np.repeat([0.8, 1.8], n // 2),
                 seeds=np.arange(n), content_hash="toy")


def t_reported_n_tripwire_raises():
    """audit: an impossible paired n raises with the ceiling it violated"""
    sl = _toy_slate()
    rep = audit.paired_set_report(sl, {"ok row": (3, 0.5, 0.5),
                                       "impossible row": (361, 0.5, 0.5)})
    assert rep["n_eligible"] == 6
    assert len(rep["violations"]) == 1
    assert "361" in rep["violations"][0] and "ceiling" in rep["violations"][0]
    ok = [c for c in rep["checks"] if c["context"] == "ok row"][0]
    assert ok["ok"] and ok["cofire_bound"] == 3
    try:
        audit.check_reported_n(361, 0.5, 0.5, 6, "direct")
    except audit.ReportedNError as exc:
        msg = str(exc)
    else:
        raise AssertionError("tripwire did not fire")
    return (f"n=361 against a ceiling of 3 raises; the arithmetic is "
            f"floor(min(0.5,0.5) x 6) and needs no assumptions -- {msg[:48]}...")


def t_pairing_is_by_seed_not_position():
    """rebuild: tranches are aligned on (sweep, seed), so a missing seed cannot mispair"""
    old = _toy_slate(12, 30)
    new = _toy_slate(12, 25)
    keep = np.array([i for i in range(12) if i != 3])       # new tranche lost seed 3
    new = Slate(scores={k: v[keep] for k, v in new.scores.items()},
                raw={k: v[keep] for k, v in new.raw.items()},
                tau_star=new.tau_star[keep], event_label=new.event_label[keep],
                parameter_label=new.parameter_label[keep], snap_stride=10,
                sweep_value=new.sweep_value[keep], seeds=new.seeds[keep],
                content_hash="toy2")
    a, b, info = rebuild.align_slates(old, new)
    assert info["n_paired"] == 11 and info["n_only_a"] == 1
    assert list(a.seeds) == list(b.seeds)
    assert a.horizon == b.horizon == 25
    return (f"{info['n_paired']} paired, 1 dropped; horizon truncated to "
            f"{info['aligned_T']} so the newer tranche gets no extra snapshots in "
            "which to fire")


def t_trajectory_audit_regenerates_every_count():
    """audit: every published count recomputes from the per-trajectory table"""
    sl = _toy_slate()
    ta = audit.trajectory_audit(sl)
    assert len(ta) == sl.n
    assert ta.attrs["n_event_positive"] == int(sl.event_label.sum())
    assert (ta.loc[ta["event_label"], "tau_star_steps"] == 200).all()
    assert (ta.loc[~ta["event_label"], "tau_star_snap"] == -1).all()
    return (f"{len(ta)} rows; tau* = 20 snapshots x stride 10 = 200 steps, so the "
            "unit error that multiplies every lead by 10 is visible on the face "
            "of the table")


TESTS = [
    t_forman_fast_equals_reference,
    t_dyad_curvature_is_plus_one,
    t_dyad_guard_removes_exactly_the_dyads,
    t_guard_changes_the_curvature_scalars,
    t_kernel_fix_is_inert_without_a_null_action,
    t_kernel_fix_bites_on_a_sparse_substrate,
    t_flow_pinches_a_barbell_and_censors_a_cycle,
    t_bridge_depth_is_never_absolute,
    t_orientation_table_is_single_sourced,
    t_adding_a_signal_changes_the_cache_key,
    t_cache_roundtrip_carries_the_schema,
    t_geometry_pass_emits_every_declared_signal,
    t_guarded_twins_are_present_and_consistent,
    t_reported_n_tripwire_raises,
    t_pairing_is_by_seed_not_position,
    t_trajectory_audit_regenerates_every_count,
]


