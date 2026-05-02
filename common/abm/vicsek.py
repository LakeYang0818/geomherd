"""
Vicsek (1995) self-propelled particles — cross-domain demonstrator for
Paper 1 Diagnostic D6.

Standard 2-D Vicsek model: N particles move at constant speed v_0 in a
periodic square box of side L. At each timestep each particle aligns its
velocity to the average direction of neighbours within radius r, plus
angular noise η drawn uniformly from [-η/2, η/2].

The model exhibits a noise-driven order-disorder phase transition:
  η > η_c  →  disordered (low polarization)
  η < η_c  →  ordered (flocking; high polarization)

Order parameter:  φ(t) = |Σ_i v_i(t)| / (N v_0)

The interaction graph at time t is the radius-r proximity graph; this is
exactly the object Paper 1's curvature diagnostics consume.

This is a single-file, NumPy-only, fully vectorised implementation. Runs
N=1000, T=2000 in ≲ 30 s on a laptop CPU.

References
----------
Vicsek, Czirók, Ben-Jacob, Cohen, Shochet (PRL 1995, 75:1226)
Grégoire & Chaté (PRL 2004) — finite-size scaling of the transition
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import networkx as nx
import numpy as np


@dataclass
class VicsekParams:
    """Vicsek simulator parameters.

    Attributes
    ----------
    N : int
        Number of particles.
    L : float
        Side length of the periodic box. Density ρ = N / L².
    v0 : float
        Constant particle speed.
    r : float
        Interaction radius for neighbour averaging.
    eta : float
        Angular noise strength ∈ [0, 2π]. The order-disorder transition
        in 2-D is around η_c ≈ 2.0 at ρ = 1.0 (Grégoire & Chaté 2004).
    T : int
        Number of timesteps to simulate.
    dt : float
        Time-step size.
    seed : int or None
    """
    N: int = 1000
    L: float = 32.0      # density ρ = N/L² ≈ 1
    v0: float = 0.5
    r: float = 1.0
    eta: float = 2.0     # near-critical default
    T: int = 2000
    dt: float = 1.0
    seed: Optional[int] = None


class VicsekModel:
    """Standard 2-D Vicsek self-propelled particle simulator.

    Periodic boundary conditions. Spatial neighbours computed via a
    cell-list (grid hashing) to keep cost O(N) instead of O(N²) per step.
    """

    def __init__(self, params: Optional[VicsekParams] = None):
        self.params = params or VicsekParams()
        self.rng = np.random.default_rng(self.params.seed)
        self._init_state()

    def _init_state(self):
        p = self.params
        # Positions uniform in [0, L)²
        self.positions = self.rng.uniform(0.0, p.L, size=(p.N, 2))
        # Headings uniform in [-π, π)
        self.theta = self.rng.uniform(-np.pi, np.pi, size=p.N)
        # Velocity vectors (kept consistent with theta)
        self._update_velocities()
        # Trajectory storage
        self._t = 0
        self.theta_history: List[np.ndarray] = []
        self.position_history: List[np.ndarray] = []
        self.polarization_history: List[float] = []
        # Cell list parameters
        self._n_cells = max(1, int(np.floor(p.L / p.r)))
        self._cell_size = p.L / self._n_cells

    def _update_velocities(self):
        self.velocities = self.params.v0 * np.column_stack(
            [np.cos(self.theta), np.sin(self.theta)]
        )

    # ── Cell-list based neighbour finding (O(N) per step) ─────────────────────

    def _build_cell_list(self) -> dict:
        cells: dict = {}
        coords = (self.positions / self._cell_size).astype(int)
        coords = np.mod(coords, self._n_cells)
        for i, (cx, cy) in enumerate(coords):
            cells.setdefault((int(cx), int(cy)), []).append(i)
        return cells

    def _neighbour_indices(self, cells: dict) -> List[np.ndarray]:
        """Return list[i] → np.ndarray of indices within radius r of particle i."""
        p = self.params
        N = p.N
        coords = (self.positions / self._cell_size).astype(int)
        coords = np.mod(coords, self._n_cells)
        nbrs: List[np.ndarray] = [None] * N

        for i in range(N):
            cx, cy = int(coords[i, 0]), int(coords[i, 1])
            candidates: List[int] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    key = ((cx + dx) % self._n_cells, (cy + dy) % self._n_cells)
                    if key in cells:
                        candidates.extend(cells[key])
            if not candidates:
                nbrs[i] = np.array([i], dtype=int)
                continue
            cand_arr = np.asarray(candidates, dtype=int)
            d = self.positions[cand_arr] - self.positions[i]
            # minimum-image periodic boundary
            d -= p.L * np.round(d / p.L)
            mask = np.einsum("ij,ij->i", d, d) <= p.r * p.r
            nbrs[i] = cand_arr[mask]
        return nbrs

    # ── Public API ───────────────────────────────────────────────────────────

    def step(self) -> dict:
        """Advance one Vicsek timestep."""
        p = self.params
        cells = self._build_cell_list()
        nbrs = self._neighbour_indices(cells)

        # Vectorised heading update via per-particle averaged sin/cos.
        new_theta = np.zeros_like(self.theta)
        for i in range(p.N):
            ix = nbrs[i]
            if len(ix) == 0:
                new_theta[i] = self.theta[i]
                continue
            mean_sin = float(np.sin(self.theta[ix]).mean())
            mean_cos = float(np.cos(self.theta[ix]).mean())
            new_theta[i] = np.arctan2(mean_sin, mean_cos)

        # Add scalar angular noise
        noise = self.rng.uniform(-p.eta / 2.0, p.eta / 2.0, size=p.N)
        self.theta = (new_theta + noise + np.pi) % (2 * np.pi) - np.pi

        self._update_velocities()
        # Position update with periodic boundary
        self.positions = (self.positions + self.velocities * p.dt) % p.L

        phi = float(np.linalg.norm(self.velocities.sum(axis=0)) / (p.N * p.v0))
        self.polarization_history.append(phi)
        self._t += 1
        return {"polarization": phi}

    def simulate(self, snapshot_every: int = 50) -> dict:
        """Simulate T steps. Returns trajectory summary + snapshots."""
        p = self.params
        snaps_pos = []
        snaps_theta = []
        snaps_t = []

        for t in range(p.T):
            self.step()
            if (t % snapshot_every) == 0:
                snaps_pos.append(self.positions.copy())
                snaps_theta.append(self.theta.copy())
                snaps_t.append(t)

        return {
            "polarization": np.asarray(self.polarization_history),
            "snapshots_pos": snaps_pos,
            "snapshots_theta": snaps_theta,
            "snapshots_t": snaps_t,
            "params": p,
        }

    def get_interaction_graph(self) -> nx.Graph:
        """Build the current radius-r proximity graph (the object Paper 1
        diagnostics consume).

        Edge weights are 1.0 (Vicsek treats neighbours equally).
        """
        p = self.params
        cells = self._build_cell_list()
        nbrs = self._neighbour_indices(cells)
        G = nx.Graph()
        G.add_nodes_from(range(p.N))
        for i in range(p.N):
            for j in nbrs[i]:
                if j > i:
                    G.add_edge(int(i), int(j), weight=1.0)
        return G


def eta_sweep(
    eta_values: np.ndarray,
    n_seeds: int = 5,
    N: int = 500,
    L: Optional[float] = None,
    T: int = 1000,
    r: float = 1.0,
    v0: float = 0.5,
    snapshot_every: int = 100,
    verbose: bool = True,
):
    """Run Vicsek across η values × seeds. Returns nested dict for D6.

    For each (η, seed):
      * polarization_mean (last quarter of trajectory)
      * one mid-trajectory snapshot for graph analysis
    """
    if L is None:
        L = float(np.sqrt(N))  # density ρ = 1
    out: dict = {"eta": np.asarray(eta_values), "seeds": list(range(n_seeds)),
                 "polarization": np.zeros((len(eta_values), n_seeds)),
                 "graphs": [[None] * n_seeds for _ in range(len(eta_values))],
                 "snapshots": [[None] * n_seeds for _ in range(len(eta_values))]}

    for ei, eta in enumerate(eta_values):
        for s in range(n_seeds):
            params = VicsekParams(
                N=N, L=L, v0=v0, r=r, eta=float(eta), T=T,
                seed=int(1000 * ei + s),
            )
            model = VicsekModel(params)
            res = model.simulate(snapshot_every=snapshot_every)
            phi = res["polarization"]
            out["polarization"][ei, s] = float(phi[-len(phi) // 4:].mean())
            # Take a mid-trajectory snapshot for graph analysis
            out["graphs"][ei][s] = model.get_interaction_graph()
            out["snapshots"][ei][s] = (model.positions.copy(), model.theta.copy())
            if verbose:
                print(f"  η={eta:.2f}  seed={s}  φ={out['polarization'][ei, s]:.3f}")

    return out
