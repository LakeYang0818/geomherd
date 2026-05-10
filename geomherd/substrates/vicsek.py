"""Vicsek (1995) self-propelled particles substrate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class VicsekParams:

    N: int = 600
    L: float = 24.5
    v0: float = 0.5
    r: float = 1.0
    eta: float = 2.0
    T: int = 1200
    dt: float = 1.0
    n_action_bins: int = 8
    seed: int | None = None


class VicsekSimulator:

    def __init__(self, params: VicsekParams | None = None):
        self.params = params or VicsekParams()
        self.rng = np.random.default_rng(self.params.seed)
        self._init_state()

    def _init_state(self) -> None:
        p = self.params
        self.positions = self.rng.uniform(0.0, p.L, size=(p.N, 2))
        self.theta = self.rng.uniform(-np.pi, np.pi, size=p.N)
        self._update_velocities()
        self._t = 0
        self._n_cells = max(1, int(np.floor(p.L / p.r)))
        self._cell_size = p.L / self._n_cells
        self.theta_history = np.zeros((p.T, p.N), dtype=np.float64)
        self.position_history = np.zeros((p.T + 1, p.N, 2), dtype=np.float64)
        self.position_history[0] = self.positions
        self.polarization_history = np.zeros(p.T, dtype=np.float64)
        self.action_history = np.zeros((p.T, p.N), dtype=np.int8)

    def _update_velocities(self) -> None:
        self.velocities = self.params.v0 * np.column_stack(
            [np.cos(self.theta), np.sin(self.theta)],
        )

    def _build_cell_list(self) -> dict[tuple[int, int], list[int]]:
        coords = (self.positions / self._cell_size).astype(int)
        coords = np.mod(coords, self._n_cells)
        cells: dict[tuple[int, int], list[int]] = {}
        for i, (cx, cy) in enumerate(coords):
            cells.setdefault((int(cx), int(cy)), []).append(i)
        return cells

    def _neighbour_indices(
        self,
        cells: dict[tuple[int, int], list[int]],
    ) -> list[np.ndarray]:
        p = self.params
        N = p.N
        coords = (self.positions / self._cell_size).astype(int)
        coords = np.mod(coords, self._n_cells)
        nbrs: list[np.ndarray] = [np.array([], dtype=int)] * N
        for i in range(N):
            cx, cy = int(coords[i, 0]), int(coords[i, 1])
            candidates: list[int] = []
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
            d -= p.L * np.round(d / p.L)
            mask = np.einsum("ij,ij->i", d, d) <= p.r * p.r
            nbrs[i] = cand_arr[mask]
        return nbrs

    def _heading_to_action(self, theta: np.ndarray) -> np.ndarray:
        n_bins = self.params.n_action_bins
        bin_idx = np.floor((theta + np.pi) / (2 * np.pi) * n_bins).astype(np.int64)
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
        return bin_idx.astype(np.int8) - (n_bins // 2)

    def _step_timestep(self, t: int) -> None:
        p = self.params
        cells = self._build_cell_list()
        nbrs = self._neighbour_indices(cells)
        new_theta = np.zeros_like(self.theta)
        for i in range(p.N):
            ix = nbrs[i]
            if len(ix) == 0:
                new_theta[i] = self.theta[i]
                continue
            mean_sin = float(np.sin(self.theta[ix]).mean())
            mean_cos = float(np.cos(self.theta[ix]).mean())
            new_theta[i] = np.arctan2(mean_sin, mean_cos)
        noise = self.rng.uniform(-p.eta / 2.0, p.eta / 2.0, size=p.N)
        self.theta = (new_theta + noise + np.pi) % (2 * np.pi) - np.pi

        self._update_velocities()
        self.positions = (self.positions + self.velocities * p.dt) % p.L
        phi = float(np.linalg.norm(self.velocities.sum(axis=0)) / (p.N * p.v0))

        self.theta_history[t] = self.theta
        self.position_history[t + 1] = self.positions
        self.polarization_history[t] = phi
        self.action_history[t] = self._heading_to_action(self.theta)

    def simulate(self) -> dict[str, Any]:
        for t in range(self.params.T):
            self._step_timestep(t)
        return {
            "actions": self.action_history,
            "positions": self.position_history,
            "polarization": self.polarization_history,
            "theta_history": self.theta_history,
        }
