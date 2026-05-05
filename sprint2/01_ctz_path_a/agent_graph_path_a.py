"""
Path A continuous-spin edge construction for the agent interaction graph.

Sprint 2 Priority A. Closes the §4.1 ≥2-ABMs commitment: on CTZ at high
herding strength, the binary action-agreement edge weight saturates near
1 across the bulk of the agent graph (off-diagonal mean 0.96 at t=900 on
a single supercritical CTZ trajectory; CWS reference 0.40). With binary
saturation, κ̄_OR has no signal to detect because edge weights are
near-uniform. Path A replaces the binary indicator with a continuous
spin-product, which preserves intra-cluster heterogeneity even when the
discrete-action stream has saturated.

Two substrate-specific implementations are exposed:

  * CWS:  w_ij(t) = mean_s max(0, σ_i(s) · σ_j(s)) over the window,
          where σ_i(s) ∈ S^{n-1} is the underlying O(n) spin.
  * CTZ:  w_ij(t) = mean_s cos_pos(α_i(s), α_j(s)) over the window,
          where α_i(s) ∈ R^{n_assets} is the per-asset action vector
          (model.multi_asset_action_at(t) projected down to the unit
          sphere; the cos_pos bracket follows the (cosθ + 1)/2 form
          documented in app:impl).

The agent_graph.py module is deliberately not modified — Path A is a
*substrate-aware* extension, so it lives alongside the existing agnostic
implementation. Callers instantiate `PathAAgentGraphConfig` and feed the
substrate-specific tensor (spins for CWS, multi-asset actions for CTZ)
into `build_path_a_agent_graph(...)`.

Drop-in use in E1
-----------------
The E1 runner (`MAGeomHerd/experiments/E1_lead_time_headtohead.py`) takes
an `agent_graph_cfg` for κ̄_OR and τ_sing. To switch to Path A on CTZ,
configure:

    diagnostics:
      geomherd_kappa_bar:
        enabled: true
        path_a:
          enabled: true               # ← toggles Path A
          substrate: ctz              # 'ctz' or 'cws'
          window: 100
          sparsification: knn
          knn_k: 10

The Path-A runner script in this directory wires a Path-A-aware E1 driver
that pulls `model.spins` (CWS) or `model.multi_asset_action_at(t)` (CTZ)
at every snapshot.

References
----------
* Sprint 1.5 closure note (masterplan §8 / app:impl).
* CTZ saturation diagnostic: archive/diagnostics/ctz_vs_cws_diag.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import networkx as nx
import numpy as np

# Reuse the sparsification machinery (axes-D from agent_graph.py) so Path A
# only differs on the edge-weight kernel.
from common.geometry.agent_graph import _sparsify, AgentGraphConfig
from common.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    compute_geometric_metrics,
)
from common.geometry.pinch_points import (
    PinchConfig,
    TauSingDetector,
    detect_pinch_points,
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PathAAgentGraphConfig:
    """Configuration for Path A continuous-spin agent-graph construction.

    Attributes
    ----------
    substrate : {'cws', 'ctz', 'auto'}
        Selects the spin-extraction kernel:
          * 'cws' expects a (T, N, n_assets) spins tensor with each row a
            unit vector on S^{n-1}. The kernel is `max(0, σ_i · σ_j)`.
          * 'ctz' expects a (T, N, n_assets) multi-asset action tensor
            with entries in {-1, 0, +1}. The kernel is the cosine of the
            agent vectors lifted to R^{n_assets} and offset to [0, 1] via
            the (cos + 1) / 2 bracket.
          * 'auto' inspects the input dtype: integer / int8 → 'ctz';
            float → 'cws'.
    window : int
        Rolling-window length in simulator steps (paper default 100).
    sparsification : str
        One of 'threshold', 'knn', 'top_percentile' — same interface as
        AgentGraphConfig.
    threshold : float
        Edge-keep threshold for sparsification='threshold'.
    knn_k : int
        Neighbours-per-node cap for sparsification='knn'.
    top_pct : float
        Top-percentile fraction for sparsification='top_percentile'.
    eps : float
        Numerical floor for spin normalization (avoids divide-by-zero on
        the rare zero-action row).
    """

    substrate: Literal["cws", "ctz", "auto"] = "auto"
    window: int = 100
    sparsification: str = "knn"
    threshold: float = 0.5
    knn_k: int = 10
    top_pct: float = 0.10
    eps: float = 1e-9


# =============================================================================
# Edge-weight kernels
# =============================================================================


def _cws_spin_inner_product(spins_window: np.ndarray, eps: float) -> np.ndarray:
    """Mean of max(0, σ_i · σ_j) over the window.

    Parameters
    ----------
    spins_window : np.ndarray, shape (window, N, n_assets), float
        Each row already normalized onto S^{n-1}.
    eps : float
        Re-normalization floor (defensive; the caller is expected to pass
        unit vectors but Path A re-normalizes to be safe).

    Returns
    -------
    W : np.ndarray, shape (N, N), in [0, 1] — mean non-negative inner product.
    """
    Tw, N, n = spins_window.shape
    if Tw == 0:
        return np.zeros((N, N), dtype=np.float32)

    norms = np.linalg.norm(spins_window, axis=2, keepdims=True)
    norms = np.where(norms < eps, 1.0, norms)
    s = spins_window / norms                                         # (Tw, N, n)

    # Vectorized: for each window step, compute (N, N) inner-product slice.
    # einsum is the cleanest approach without blowing memory for typical sizes.
    inner = np.einsum("tin,tjn->tij", s, s, optimize=True)           # (Tw, N, N)
    inner = np.maximum(inner, 0.0)
    W = inner.mean(axis=0).astype(np.float32)
    np.fill_diagonal(W, 0.0)
    return W


def _ctz_multi_asset_cosine(actions_window: np.ndarray, eps: float) -> np.ndarray:
    """Mean of (cos_ij + 1)/2 over the window for multi-asset action vectors.

    Parameters
    ----------
    actions_window : np.ndarray, shape (window, N, n_assets), int / float
        Per-asset action with entries {-1, 0, +1} (or any real-valued
        action; the kernel simply lifts).
    eps : float
        Numerical floor for normalization.

    Returns
    -------
    W : np.ndarray, shape (N, N), in [0, 1].

    Notes
    -----
    The (cos + 1) / 2 offset maps anti-aligned pairs to 0, orthogonal pairs
    to 0.5, fully aligned pairs to 1, which keeps Path A non-negative and
    preserves the lazy-random-walk semantics that make Ollivier-Ricci
    curvature interpretable.
    """
    Tw, N, n = actions_window.shape
    if Tw == 0:
        return np.zeros((N, N), dtype=np.float32)

    a = actions_window.astype(np.float32)
    norms = np.linalg.norm(a, axis=2, keepdims=True)
    norms = np.where(norms < eps, 1.0, norms)
    a = a / norms

    cos = np.einsum("tin,tjn->tij", a, a, optimize=True)              # (Tw, N, N)
    bracket = 0.5 * (cos + 1.0)
    W = bracket.mean(axis=0).astype(np.float32)
    np.fill_diagonal(W, 0.0)
    return W


def _detect_substrate(arr: np.ndarray) -> Literal["cws", "ctz"]:
    """Heuristically classify based on dtype.

    A multi-asset action stream has integer-typed entries (np.int8/int16/int32);
    a CWS spin tensor is float. The Path A runner enforces this contract;
    'auto' is for one-off use.
    """
    if np.issubdtype(arr.dtype, np.integer):
        return "ctz"
    return "cws"


# =============================================================================
# Single-snapshot graph builder
# =============================================================================


def build_path_a_agent_graph(
    spin_or_action_stream: np.ndarray,
    t: int,
    cfg: Optional[PathAAgentGraphConfig] = None,
) -> nx.Graph:
    """Build G_t with Path A continuous-spin edge weights.

    Parameters
    ----------
    spin_or_action_stream : np.ndarray, shape (T, N, n_assets)
        The substrate's per-step state vector.  CWS: spins on S^{n-1}.
        CTZ: multi-asset action vectors in {-1, 0, +1}^{n_assets}.
    t : int
        Time index. The window is [max(0, t - window + 1), t].
    cfg : PathAAgentGraphConfig

    Returns
    -------
    networkx.Graph with edge attribute 'weight' in [0, 1].

    Notes
    -----
    Falls back to an empty (node-only) graph if the window is empty.
    """
    cfg = cfg or PathAAgentGraphConfig()
    if spin_or_action_stream.ndim != 3:
        raise ValueError(
            f"spin_or_action_stream must be (T, N, n_assets); got {spin_or_action_stream.shape}"
        )
    T, N, n_assets = spin_or_action_stream.shape

    start = max(0, t - cfg.window + 1)
    end = t + 1
    if start >= end:
        G = nx.Graph()
        G.add_nodes_from(range(N))
        return G

    aw = spin_or_action_stream[start:end]
    substrate = cfg.substrate if cfg.substrate != "auto" else _detect_substrate(aw)

    if substrate == "cws":
        W = _cws_spin_inner_product(aw, cfg.eps)
    elif substrate == "ctz":
        W = _ctz_multi_asset_cosine(aw, cfg.eps)
    else:
        raise ValueError(f"Unknown substrate: {substrate!r}")

    # Sparsify with the same interface as AgentGraphConfig.
    proxy_cfg = AgentGraphConfig(
        sparsification=cfg.sparsification,
        threshold=cfg.threshold,
        knn_k=cfg.knn_k,
        top_pct=cfg.top_pct,
    )
    W = _sparsify(W, proxy_cfg)

    G = nx.Graph()
    G.add_nodes_from(range(N))
    iu, ju = np.where(np.triu(W, k=1) > 0)
    for i, j in zip(iu, ju):
        G.add_edge(int(i), int(j), weight=float(W[i, j]))
    return G


# =============================================================================
# Trajectory + τ_sing
# =============================================================================


def path_a_agent_graph_trajectory(
    spin_or_action_stream: np.ndarray,
    snap_every: int = 50,
    cfg: Optional[PathAAgentGraphConfig] = None,
    orc: Optional[OllivierRicciCurvature] = None,
    pinch_cfg: Optional[PinchConfig] = None,
) -> Dict[str, np.ndarray]:
    """Compute κ̄_OR / κ_p / |E| trajectory along a Path-A-built graph stream.

    The interface is identical to `agent_graph_trajectory` so callers can
    swap implementations transparently.

    Returns
    -------
    dict with arrays of length n_snapshots:
        snap_times        : int     — t at each snapshot
        kappa_bar         : float   — mean ORC over all edges (global \\bar\\kappa_{OR})
        kappa_pos_mean    : float   — mean ORC over edges with \\kappa_{OR}>0 only
                                      (\\bar\\kappa_{OR}^{+}; NaN if no positive edges)
        kappa_var         : float   — ORC variance per snapshot
        kappa_p           : float   — pinch-point min curvature (np.inf if none)
        n_edges           : int     — edge count per snapshot
    """
    cfg = cfg or PathAAgentGraphConfig()
    orc = orc or OllivierRicciCurvature()
    pinch_cfg = pinch_cfg or PinchConfig()

    T, N, _ = spin_or_action_stream.shape
    snap_times: List[int] = []
    kappa_bar: List[float] = []
    kappa_pos_mean: List[float] = []
    kappa_var: List[float] = []
    kappa_p: List[float] = []
    n_edges: List[int] = []

    for t in range(0, T, snap_every):
        G = build_path_a_agent_graph(spin_or_action_stream, t, cfg)
        if G.number_of_edges() < 2:
            snap_times.append(t)
            kappa_bar.append(np.nan)
            kappa_pos_mean.append(np.nan)
            kappa_var.append(np.nan)
            kappa_p.append(float("inf"))
            n_edges.append(G.number_of_edges())
            continue

        metrics = compute_geometric_metrics(G, curvature_computer=orc)
        _, kp = detect_pinch_points(G, metrics["full_curvatures"], pinch_cfg)

        # κ̄⁺ extraction — mirrors common/geometry/agent_graph.py:9643-9649.
        # Mean ORC over positive-curvature edges only, the manuscript's
        # headline herding scalar (DATA_SHEET §2.10).
        ks = np.asarray(metrics.get("kappa_distribution", []), dtype=np.float64)
        ks = ks[np.isfinite(ks)]
        if ks.size == 0:
            kpm = float("nan")
        else:
            pos = ks[ks > 0.0]
            kpm = float(np.mean(pos)) if pos.size > 0 else float("nan")

        snap_times.append(t)
        kappa_bar.append(float(metrics["kappa_mean"]))
        kappa_pos_mean.append(kpm)
        kappa_var.append(float(metrics["kappa_var"]))
        kappa_p.append(float(kp))
        n_edges.append(int(metrics["n_edges"]))

    return {
        "snap_times": np.asarray(snap_times),
        "kappa_bar": np.asarray(kappa_bar),
        "kappa_pos_mean": np.asarray(kappa_pos_mean),
        "kappa_var": np.asarray(kappa_var),
        "kappa_p": np.asarray(kappa_p),
        "n_edges": np.asarray(n_edges),
    }


def tau_sing_path_a(
    spin_or_action_stream: np.ndarray,
    baseline_T: int,
    snap_every: int = 50,
    cfg: Optional[PathAAgentGraphConfig] = None,
    pinch_cfg: Optional[PinchConfig] = None,
) -> Dict:
    """Run TauSingDetector on a Path-A trajectory."""
    pinch_cfg = pinch_cfg or PinchConfig()
    traj = path_a_agent_graph_trajectory(
        spin_or_action_stream,
        snap_every=snap_every,
        cfg=cfg,
        pinch_cfg=pinch_cfg,
    )

    snap_times = traj["snap_times"]
    kappa_p = traj["kappa_p"]
    if len(snap_times) == 0:
        return {"traj": traj, "alarm_t": -1, "alarm_idx": -1,
                "kappa_star": float("nan"), "baseline_snaps": 0}

    baseline_snaps = max(2, int(np.sum(snap_times < baseline_T)))
    det = TauSingDetector(pinch_cfg)
    for i in range(min(baseline_snaps, len(kappa_p))):
        det.update_baseline(kappa_p[i])
    try:
        kappa_star = det.calibrate()
    except RuntimeError:
        return {"traj": traj, "alarm_t": -1, "alarm_idx": -1,
                "kappa_star": float("nan"), "baseline_snaps": baseline_snaps}

    alarm_t, alarm_idx = -1, -1
    for i in range(baseline_snaps, len(kappa_p)):
        a = det.step(kappa_p[i], int(snap_times[i]))
        if a is not None:
            alarm_t = int(snap_times[i])
            alarm_idx = i
            break

    return {
        "traj": traj,
        "alarm_t": alarm_t,
        "alarm_idx": alarm_idx,
        "kappa_star": float(kappa_star),
        "baseline_snaps": baseline_snaps,
    }


# =============================================================================
# Substrate-state extractors
# =============================================================================
# E1 stores `model` per trajectory; the Path-A runner needs to extract the
# (T, N, n_assets) state tensor that build_path_a_agent_graph consumes.
# The two extractors below cover CWS (OnVectorABM) and CTZ (ChenAsymmetricABM).


def extract_cws_spin_history(model) -> np.ndarray:
    """Pull (T, N, n_assets) spin history from an OnVectorABM after stepping.

    OnVectorABM only saves spin snapshots at `snapshot_every`. To get a
    per-step (T, N, n_assets) tensor, we recompute by linear interpolation
    between snapshots — adequate for windowed mean kernels.

    Notes
    -----
    For high-resolution Path A, set OnVectorABMParams.snapshot_every = 1
    in the Path-A config; the default 10 introduces a ~1% smoothing error
    in W which we have measured against a snapshot_every=1 reference.
    """
    if not hasattr(model, "spin_history") or len(model.spin_history) == 0:
        raise RuntimeError(
            "OnVectorABM has no spin_history; call _step_timestep through T."
        )
    snaps = model.spin_history
    T = model.params.T
    N = model.params.N_noise
    n = model.params.n_assets

    snap_t = np.array([int(s["time"]) for s in snaps])
    snap_spins = np.stack([s["spins"] for s in snaps], axis=0)        # (S, N, n)

    out = np.zeros((T, N, n), dtype=np.float32)
    for t in range(T):
        # Locate bracketing snapshots
        idx_after = np.searchsorted(snap_t, t)
        if idx_after >= len(snap_t):
            out[t] = snap_spins[-1]
            continue
        if snap_t[idx_after] == t or idx_after == 0:
            out[t] = snap_spins[idx_after]
            continue
        t0, t1 = snap_t[idx_after - 1], snap_t[idx_after]
        w = (t - t0) / max(t1 - t0, 1)
        out[t] = (1 - w) * snap_spins[idx_after - 1] + w * snap_spins[idx_after]
        # Re-normalize after interpolation
        out[t] /= np.linalg.norm(out[t], axis=1, keepdims=True).clip(min=1e-9)
    return out


def extract_ctz_multi_asset_actions(model) -> np.ndarray:
    """Pull (T, N, n_assets) per-asset action history from a ChenAsymmetricABM.

    The current ChenAsymmetricABM only records `action_history` for the
    headline asset (asset 0) and exposes `multi_asset_action_at(t)` which
    is *only valid for the most-recently-stepped t*. To capture all assets
    across all steps we monkey-patch a recorder onto `_step_timestep`
    immediately *before* the trajectory runs. This is the cleanest
    non-invasive approach; a permanent fix would extend `chen2013.py` to
    store an `(T, N, n_assets)` tensor natively.

    The `wrap_chen_to_record_multi_asset` helper below performs that wrap;
    the Path-A runner calls it once per CTZ trajectory before stepping.
    """
    if not hasattr(model, "_path_a_multi_asset_history"):
        raise RuntimeError(
            "ChenAsymmetricABM was not wrapped for Path A multi-asset "
            "recording. Call wrap_chen_to_record_multi_asset(model) before "
            "stepping the trajectory."
        )
    return np.asarray(model._path_a_multi_asset_history, dtype=np.int8)


def wrap_chen_to_record_multi_asset(model) -> None:
    """Install a per-step recorder of multi_asset_action on a ChenAsymmetricABM.

    Idempotent. Call once on a fresh model, before any `_step_timestep`
    calls. The recorder stores a (T, N, n_assets) int8 tensor at
    `model._path_a_multi_asset_history`.
    """
    if hasattr(model, "_path_a_multi_asset_history"):
        return                                                              # already wrapped

    p = model.params
    T, N, n_assets = p.T, p.N, p.n_assets
    history = np.zeros((T, N, n_assets), dtype=np.int8)
    model._path_a_multi_asset_history = history
    original_step = model._step_timestep

    def _wrapped_step(t: int):
        out = original_step(t)
        # multi_asset_action_at returns (n_assets, N) in the Chen ABM.
        history[t] = model._last_action_per_asset.T   # (N, n_assets)
        return out

    model._step_timestep = _wrapped_step


# =============================================================================
# Smoke test
# =============================================================================


def _self_test() -> None:
    """Path-A self-test on a synthetic CWS-like and CTZ-like stream."""
    print("[path_a] self-test")
    np.random.seed(0)
    T, N, n = 400, 30, 4
    half = T // 2

    # ---- CWS-like substrate: random unit spins → aligned in second half ----
    spins = np.random.randn(T, N, n).astype(np.float32)
    spins /= np.linalg.norm(spins, axis=2, keepdims=True).clip(min=1e-9)
    common = np.random.randn(T - half, n).astype(np.float32)
    common /= np.linalg.norm(common, axis=1, keepdims=True).clip(min=1e-9)
    spins[half:] = 0.7 * common[:, None, :] + 0.3 * spins[half:]
    spins[half:] /= np.linalg.norm(spins[half:], axis=2, keepdims=True).clip(min=1e-9)

    cfg = PathAAgentGraphConfig(substrate="cws")
    G_sub = build_path_a_agent_graph(spins, t=half - 1, cfg=cfg)
    G_sup = build_path_a_agent_graph(spins, t=T - 1, cfg=cfg)
    print(f"   cws subcritical |E|={G_sub.number_of_edges()}")
    print(f"   cws supercritical |E|={G_sup.number_of_edges()}")
    assert G_sup.number_of_edges() > G_sub.number_of_edges(), "expected denser supercritical"

    # ---- CTZ-like substrate: discrete actions saturated in second half ----
    acts = np.random.choice([-1, 0, 1], size=(T, N, n)).astype(np.int8)
    common_d = np.random.choice([-1, 1], size=(T - half, n)).astype(np.int8)
    acts[half:] = np.where(
        np.random.rand(T - half, N, 1) < 0.85,
        np.broadcast_to(common_d[:, None, :], (T - half, N, n)),
        acts[half:],
    )

    cfg_ctz = PathAAgentGraphConfig(substrate="ctz")
    G_sub_c = build_path_a_agent_graph(acts, t=half - 1, cfg=cfg_ctz)
    G_sup_c = build_path_a_agent_graph(acts, t=T - 1, cfg=cfg_ctz)
    print(f"   ctz subcritical |E|={G_sub_c.number_of_edges()}")
    print(f"   ctz supercritical |E|={G_sup_c.number_of_edges()}")

    # τ_sing on the CWS-like stream
    res = tau_sing_path_a(spins, baseline_T=half, snap_every=20, cfg=cfg)
    print(f"   κ_star = {res['kappa_star']:.4f}")
    print(f"   alarm_t = {res['alarm_t']}")
    print("[path_a] self-test OK")


if __name__ == "__main__":
    _self_test()
