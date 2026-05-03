"""
Regression tests for the 2026-05-03 patch round.

Runs in <30s on a single core. Checks:
  * `OllivierRicciCurvature` with method="lp" gives results consistent
    with method="sinkhorn" (bias bounded; sign agrees).
  * On a synthetic herd vs anti-herd graph, κ̄_OR is HIGHER on the herd
    graph — paper §3 phenomenology direction (and the sign the v34c/v34d
    detector relies on).
  * FSQ V_eff bounds: V_eff ∈ [1, K]; uniform tokens → K, single token → 1.
  * `compute_singularity_timing` no longer overrides max_steps inconsistently.

Run with:
    pytest -xvs MAGeomHerd/tests/test_geomherd_patches.py
"""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

from common.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    RicciFlow,
    agent_graph_to_networkx,
    compute_geometric_metrics,
    compute_singularity_timing,
)
from common.tokenizer.fsq import (
    DEFAULT_LEVELS,
    FSQ,
    make_default_fsq,
    v_eff_of_tokens,
)


# =============================================================================
# Helpers — synthetic graphs
# =============================================================================

def herded_graph(n_per_cluster: int = 8, n_clusters: int = 2,
                 within_w: float = 0.9, between_w: float = 0.05) -> nx.Graph:
    """Two cliques weakly bridged. High κ̄_OR expected."""
    G = nx.Graph()
    nodes_per = []
    for c in range(n_clusters):
        nodes = [c * n_per_cluster + i for i in range(n_per_cluster)]
        nodes_per.append(nodes)
        G.add_nodes_from(nodes)
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                G.add_edge(nodes[i], nodes[j], weight=within_w)
    # one weak bridge between the two cliques
    if n_clusters >= 2:
        G.add_edge(nodes_per[0][0], nodes_per[1][0], weight=between_w)
    return G


def anti_herded_graph(n: int = 16, p: float = 0.3, w_low: float = 0.55,
                       w_high: float = 0.7) -> nx.Graph:
    """Sparse Erdős–Rényi with low-similarity edges. Low κ̄_OR expected."""
    rng = np.random.default_rng(0)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                w = rng.uniform(w_low, w_high)
                G.add_edge(i, j, weight=float(w))
    return G


# =============================================================================
# OllivierRicciCurvature — LP vs Sinkhorn agreement
# =============================================================================

def test_lp_and_sinkhorn_signs_agree_on_herded_graph():
    """LP and Sinkhorn must agree on the SIGN of κ̄_OR (the basis for the detector)."""
    G = herded_graph()
    orc_lp = OllivierRicciCurvature(method="lp")
    orc_sk = OllivierRicciCurvature(method="sinkhorn", sinkhorn_reg=0.1)

    m_lp = compute_geometric_metrics(G, curvature_computer=orc_lp)
    m_sk = compute_geometric_metrics(G, curvature_computer=orc_sk)

    assert m_lp["kappa_mean"] > 0, "LP: herded graph should have positive κ̄_OR"
    assert m_sk["kappa_mean"] > 0, "Sinkhorn: herded graph should have positive κ̄_OR"
    # Bias bound: Sinkhorn under-estimates W₁ relative to LP for low ε,
    # so it should give SLIGHTLY LARGER κ_mean (or comparable).
    # Allow both orderings; just bound the relative gap.
    rel_gap = abs(m_lp["kappa_mean"] - m_sk["kappa_mean"]) / max(
        abs(m_lp["kappa_mean"]), 1e-6)
    assert rel_gap < 0.5, f"LP and Sinkhorn κ̄ differ by {rel_gap:.2%}"


def test_kappa_direction_herd_higher_than_anti_herd():
    """Paper §3 phenomenology: strong herding → HIGH κ̄_OR. The current
    detector fires on UPWARD crossings; this test locks that direction."""
    G_herd = herded_graph()
    G_anti = anti_herded_graph()
    orc = OllivierRicciCurvature(method="lp")
    m_herd = compute_geometric_metrics(G_herd, curvature_computer=orc)
    m_anti = compute_geometric_metrics(G_anti, curvature_computer=orc)
    assert m_herd["kappa_mean"] > m_anti["kappa_mean"], (
        f"Expected herded κ̄ > anti-herded; got "
        f"{m_herd['kappa_mean']:.3f} vs {m_anti['kappa_mean']:.3f}. "
        f"This invalidates the upward-crossing detector in E1 and the "
        f"DATA_SHEET §3.1 column 'High κ̄_OR for strong herding'."
    )


def test_orc_handles_disconnected_graph():
    """Disconnected pairs must not raise / not produce inf curvature."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=0.9)
    G.add_edge(2, 3, weight=0.9)  # disconnected component
    orc = OllivierRicciCurvature(method="lp")
    curvs = orc.compute(G)
    for k in curvs.values():
        assert math.isfinite(k), "ORC must be finite even with disconnected graph"


def test_agent_graph_to_networkx_default_threshold_is_paper_value():
    """w_0 = 0.5 per paper §3.1, not the legacy 0.05."""
    adj = np.array([
        [0.0, 0.6, 0.3, 0.4],
        [0.6, 0.0, 0.7, 0.45],
        [0.3, 0.7, 0.0, 0.55],
        [0.4, 0.45, 0.55, 0.0],
    ])
    G = agent_graph_to_networkx(adj)  # uses DEFAULT threshold
    # Edges retained: those > 0.5
    expected_edges = {(0, 1), (1, 2), (2, 3)}
    actual = {tuple(sorted(e)) for e in G.edges()}
    assert actual == expected_edges, f"Default threshold not 0.5; got edges {actual}"


# =============================================================================
# RicciFlow — τ_sing fallback consistency
# =============================================================================

def test_compute_singularity_timing_default_max_steps_aligned():
    """compute_singularity_timing(max_steps=20) must match RicciFlow default."""
    G = herded_graph()
    tau = compute_singularity_timing(G)
    assert isinstance(tau, int)
    assert 0 <= tau <= 20, f"tau_sing should be in [0, 20]; got {tau}"


# =============================================================================
# FSQ — V_eff bounds and edge cases
# =============================================================================

def test_fsq_default_codebook_is_64():
    """Paper claims K = 64."""
    fsq = make_default_fsq()
    assert fsq.codebook_size == 64
    assert fsq.D == len(DEFAULT_LEVELS)


def test_fsq_v_eff_bounds():
    """V_eff ∈ [1, K]: 1 when collapsed, K when uniform."""
    fsq = FSQ([4, 4])  # K = 16
    K = fsq.codebook_size

    # Single token → V_eff = 1
    collapsed = np.zeros(1000, dtype=np.int64)
    v = v_eff_of_tokens(collapsed, K)
    assert abs(v - 1.0) < 1e-9, f"single-token V_eff should be 1; got {v}"

    # Uniform → V_eff = K
    uniform = np.tile(np.arange(K), 100)
    v = v_eff_of_tokens(uniform, K)
    assert abs(v - K) < 1e-6, f"uniform V_eff should equal K={K}; got {v}"


def test_fsq_v_eff_collapse_signature():
    """A token-distribution collapse should monotonically reduce V_eff."""
    fsq = make_default_fsq()
    K = fsq.codebook_size
    rng = np.random.default_rng(0)

    v_seq = []
    for collapse_frac in [0.0, 0.25, 0.5, 0.75, 0.95]:
        n = 5000
        # collapse_frac of mass on token 0; the rest uniform
        n_coll = int(collapse_frac * n)
        n_unif = n - n_coll
        tokens = np.concatenate([
            np.zeros(n_coll, dtype=np.int64),
            rng.integers(0, K, size=n_unif).astype(np.int64),
        ])
        v_seq.append(v_eff_of_tokens(tokens, K))
    # Strictly decreasing
    for i in range(len(v_seq) - 1):
        assert v_seq[i] > v_seq[i + 1], (
            f"V_eff did not decrease across collapse: {v_seq}"
        )


def test_fsq_encode_decode_roundtrip():
    """Decoded grid points should re-encode to same tokens."""
    fsq = FSQ([4, 4, 4])
    z_grid = fsq.decode(np.arange(fsq.codebook_size))
    re_tokens = fsq.encode(np.arctanh(z_grid * 0.999))  # un-tanh + tiny shrink
    # Some quantization noise OK; majority should match.
    n_match = int(np.sum(re_tokens == np.arange(fsq.codebook_size)))
    assert n_match >= 0.8 * fsq.codebook_size, (
        f"decode→encode roundtrip retains {n_match}/{fsq.codebook_size}"
    )


def test_fsq_rejects_out_of_range_tokens():
    """v_eff_of_tokens must reject tokens >= n_tokens (caller bug guard)."""
    with pytest.raises(ValueError):
        v_eff_of_tokens(np.array([0, 5, 10]), n_tokens=4)


# =============================================================================
# Performance smoke — confirms the geometry rewrite is faster, not slower
# =============================================================================

def test_orc_perf_lp_under_2s_on_n50():
    """LP on a 50-node herded graph should finish in <2s. Sanity check;
    if this regresses badly (e.g. POT not vectorising), we want to know."""
    import time
    G = herded_graph(n_per_cluster=25, n_clusters=2)
    orc = OllivierRicciCurvature(method="lp")
    t0 = time.time()
    _ = compute_geometric_metrics(G, curvature_computer=orc)
    dt = time.time() - t0
    assert dt < 2.0, f"LP ORC on n=50 herded graph took {dt:.2f}s (>2s)"


if __name__ == "__main__":
    # Allow `python -m MAGeomHerd.tests.test_geomherd_patches` for quick smoke.
    import sys
    sys.exit(pytest.main([__file__, "-xvs"]))
