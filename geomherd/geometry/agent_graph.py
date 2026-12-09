
"""Agent interaction graph built from an action stream.

Nodes are individual agents -- not persona super-nodes (which average away the
heterogeneity that creates structure) and not assets (which would rebuild the
price-correlation graph the method exists to get upstream of).
Edges are windowed action agreement.

**M-8, closed here.** `_agreement_binary` iterated `np.unique(A)`, which
includes the null action, so two agents that both did *nothing* counted as
agreeing. On the CWS substrate this is inert because the null action never
occurs -- `act = sign(sigma[i,k]) * (k+1)` with sigma on the unit sphere means
the argmax coordinate is never exactly zero -- which is precisely why it was
never caught. On a 97 %-inactive substrate the same code gives mean pair
agreement around 0.93 and every pair surviving w0 = 0.25: a complete graph
carrying no information. That is the untested path the entire real-data track
depends on, so the null action is now excluded by default and the CWS
equivalence is asserted in the smoke suite rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geomherd.geometry.components import DYAD_MIN_COMPONENT
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature


@dataclass
class AgentGraphConfig:
    edge_semantic: str = "action_corr"
    edge_weight: str = "binary"
    window: int = 100
    sparsification: str = "threshold"
    threshold: float = 0.25
    knn_k: int = 20
    top_pct: float = 0.10
    min_coactive: int = 1
    #: M-8. False excludes mutual inactivity from agreement. Set True only to
    #: reproduce a pre-WO-4 number, and say so when you do.
    include_null_action: bool = False
    null_action: int = 0
    #: Components smaller than this are masked when the guarded curvature
    #: scalars are aggregated (M-7). Graph construction itself is untouched.
    min_component: int = DYAD_MIN_COMPONENT


def _agreement_binary(A: np.ndarray, include_null: bool = False,
                      null_action: int = 0) -> np.ndarray:
    """Fraction of window steps on which each pair took the identical action.

    With `include_null=False` the null action is not an action: two agents that
    both abstained have agreed on nothing. The denominator stays the full window
    either way, so the statistic remains "share of the window spent agreeing"
    rather than becoming a conditional rate -- that variant is
    `_agreement_coactive`, and conflating the two would silently change the
    meaning of `threshold`.
    """
    T, N = A.shape
    vals = np.unique(A)
    if not include_null:
        vals = vals[vals != null_action]
    W = np.zeros((N, N), dtype=np.float64)
    for v in vals:
        ind = (A == v).astype(np.float64)
        W += ind.T @ ind
    W /= max(T, 1)
    np.fill_diagonal(W, 0.0)
    return W


def _agreement_coactive(A: np.ndarray, min_coactive: int = 1,
                        null_action: int = 0) -> np.ndarray:
    """Agreement *conditional on both agents acting*.

    Unconditional agreement saturates near the sparsification threshold when
    agents are inactive most of the time, so the herding clique never densifies.
    Conditioning on co-activity restores the disorder-to-alignment separation.
    """
    T, N = A.shape
    act = (A != null_action).astype(np.float64)
    both = act.T @ act
    vals = np.unique(A[A != null_action])
    agree = np.zeros((N, N), dtype=np.float64)
    for v in vals:
        ind = (A == v).astype(np.float64)
        agree += ind.T @ ind
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(both >= max(min_coactive, 1), agree / np.maximum(both, 1e-12), 0.0)
    np.fill_diagonal(W, 0.0)
    return W


def _agreement_cosine_raw(A: np.ndarray) -> np.ndarray:
    """LEGACY: cosine of the raw integer action codes. Do not use for claims.

    The action codes are categorical (sign x asset index), so treating them as
    numbers makes "long asset 4" four times "long asset 1" and the opposite of
    "short asset 4". This is what the submitted cosine ablation computed; it is
    kept only so that number can be reproduced and explained.
    """
    X = A.astype(np.float64)
    norms = np.linalg.norm(X, axis=0)
    norms[norms == 0] = 1.0
    W = (X.T @ X) / np.outer(norms, norms)
    np.fill_diagonal(W, 0.0)
    return np.clip(W, 0.0, None)


def _agreement_imitation(A: np.ndarray, null_action: int = 0) -> np.ndarray:
    """Lagged imitation: share of i's switches that land on j's previous action.

    Synchronous agreement cannot tell copying from a common driver; a switch onto
    the action a specific other held one step earlier is the behavioural trace of
    copying. Symmetrised so the graph stays undirected.
    """
    A = np.asarray(A)
    sw = (A[1:] != A[:-1]) & (A[1:] != null_action)
    hit = A[1:][:, :, None] == A[:-1][:, None, :]
    num = (sw[:, :, None] & hit).sum(axis=0).astype(float)
    den = sw.sum(axis=0).astype(float)[:, None]
    W = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    return W


def _agreement_cosine(A: np.ndarray, include_null: bool = False,
                      null_action: int = 0) -> np.ndarray:
    """Cosine similarity of the ONE-HOT lifted action sequences.

    Each agent's window becomes a (T x K) indicator matrix flattened to a vector.
    The dot product of two such vectors counts the steps on which the agents took
    the same (non-null) action, and each norm is the square root of the agent's
    number of non-null steps:

        cos(i, j) = agree(i, j) / sqrt(active(i) * active(j))

    On a substrate with no null action (CWS position mode) every agent is active
    on every step, so this is EXACTLY the binary agreement frequency. The cosine
    ablation therefore cannot "remove the herding signal" when it is computed as
    the paper describes; the collapse the submission reported came from
    `_agreement_cosine_raw`.
    """
    A = np.asarray(A)
    vals = np.unique(A)
    if not include_null:
        vals = vals[vals != null_action]
    T, N = A.shape
    agree = np.zeros((N, N), dtype=np.float64)
    active = np.zeros(N, dtype=np.float64)
    for v in vals:
        ind = (A == v).astype(np.float64)
        agree += ind.T @ ind
        active += ind.sum(axis=0)
    den = np.sqrt(np.outer(active, active))
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(den > 0, agree / den, 0.0)
    np.fill_diagonal(W, 0.0)
    return W


<<<<<<< HEAD
def _agreement_chance_adjusted(A: np.ndarray, include_null: bool = False,
                               null_action: int = 0) -> np.ndarray:
    """Agreement frequency corrected for the agents' own action marginals.

    Camera-ready control for the action-frequency confound: two independent
    agents that both mostly hold agree often without coordinating. With
    p_i(a) the share of the window agent i spent on action a, the chance rate is
    e_ij = sum_a p_i(a) p_j(a) over the same actions the binary kernel counts,
    and the weight is the Cohen-style excess (w_ij - e_ij) / (1 - e_ij),
    clipped at zero so that sparsification keeps only above-chance pairs.
    """
    T, N = A.shape
    W = _agreement_binary(A, include_null, null_action)
    vals = np.unique(A)
    if not include_null:
        vals = vals[vals != null_action]
    E = np.zeros((N, N), dtype=np.float64)
    for v in vals:
        p = (A == v).mean(axis=0)
        E += np.outer(p, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(E < 1.0, (W - E) / (1.0 - E), 0.0)
    K = np.clip(np.nan_to_num(K, nan=0.0), 0.0, 1.0)
    np.fill_diagonal(K, 0.0)
    return K


=======
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
def _sparsify(W: np.ndarray, cfg: AgentGraphConfig) -> np.ndarray:
    S = W.copy()
    mode = cfg.sparsification
    if mode == "threshold":
        S[S < cfg.threshold] = 0.0
    elif mode == "knn":
        k = min(cfg.knn_k, S.shape[0] - 1)
        keep = np.zeros_like(S, dtype=bool)
        for i in range(S.shape[0]):
            idx = np.argsort(S[i])[::-1][:k]
            keep[i, idx] = True
        keep |= keep.T
        S = np.where(keep, S, 0.0)
    elif mode == "top_pct":
        iu = np.triu_indices(S.shape[0], 1)
        v = S[iu]
        nz = v[v > 0]
        if nz.size:
            cut = np.quantile(nz, 1.0 - cfg.top_pct)
            S[S < cut] = 0.0
    elif mode != "none":
        raise ValueError(f"unknown sparsification {mode!r}")
    np.fill_diagonal(S, 0.0)
    return S


def build_agent_graph(actions_window: np.ndarray, cfg: AgentGraphConfig) -> np.ndarray:
    A = np.asarray(actions_window)
    if cfg.edge_semantic == "coactive_agreement":
        W = _agreement_coactive(A, cfg.min_coactive, cfg.null_action)
    elif cfg.edge_weight == "cosine":
        W = _agreement_cosine(A, cfg.include_null_action, cfg.null_action)
    elif cfg.edge_weight == "cosine_raw":
        W = _agreement_cosine_raw(A)
    elif cfg.edge_weight == "imitation":
        W = _agreement_imitation(A, cfg.null_action)
<<<<<<< HEAD
    elif cfg.edge_weight == "chance_adjusted":
        W = _agreement_chance_adjusted(A, cfg.include_null_action, cfg.null_action)
=======
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
    else:
        W = _agreement_binary(A, cfg.include_null_action, cfg.null_action)
    return _sparsify(W, cfg)


def collision_probability(actions_window: np.ndarray,
                          cfg: AgentGraphConfig | None = None) -> float:
    """Chance agreement between two independent agents drawing the observed marginal.

    If this is not strictly below the sparsification threshold, edges are being
    retained by coincidence and every downstream number is measuring noise. Read
    it on the CALM pool only: pooled over a coordinating regime it is inflated
    by the signal itself and will trip on a healthy configuration.
    """
    cfg = cfg or AgentGraphConfig()
    A = np.asarray(actions_window)
    vals, counts = np.unique(A, return_counts=True)
    if not cfg.include_null_action:
        keep = vals != cfg.null_action
        vals, counts = vals[keep], counts[keep]
    total = int(A.size)
    if total == 0 or counts.size == 0:
        return 0.0
    p = counts.astype(float) / float(total)
    return float(np.sum(p ** 2))


def agent_graph_trajectory(
    actions: np.ndarray,
    snap_every: int = 50,
    cfg: AgentGraphConfig | None = None,
    orc: OllivierRicciCurvature | None = None,
    kappa_pos_threshold: float = 0.1,
) -> dict:
    """One geometry pass: curvature of every snapshot graph along a trajectory."""
    cfg = cfg or AgentGraphConfig()
    orc = orc or OllivierRicciCurvature()
    A = np.asarray(actions)
    T = A.shape[0]
    snap_times, curvatures, kpm, dens, graphs = [], [], [], [], []
    t = cfg.window
    while t <= T:
        W = build_agent_graph(A[t - cfg.window:t], cfg)
        K = orc.compute(W)
        iu = np.triu_indices(W.shape[0], 1)
        vals = K[iu]
        vals = vals[np.isfinite(vals)]
        snap_times.append(t)
        curvatures.append(vals)
        graphs.append(W)
        pos = vals[vals > kappa_pos_threshold]
        kpm.append(float(pos.mean()) if pos.size else 0.0)
        dens.append(float((W[iu] > 0).mean()))
        t += snap_every
    return {
        "snap_times": np.asarray(snap_times, dtype=int),
        "full_curvatures": curvatures,
        "graphs": graphs,
        "kappa_pos_mean": np.asarray(kpm, dtype=float),
        "density": np.asarray(dens, dtype=float),
    }


