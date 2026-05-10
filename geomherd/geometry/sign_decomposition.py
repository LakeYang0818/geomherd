"""Sign decomposition of edge curvatures."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np


@dataclass
class SignDecompositionConfig:

    kappa_plus: float = 0.1
    kappa_minus: float = -0.1


def sign_decompose_edges(
    edge_curvatures: dict[tuple[Hashable, Hashable], float],
    cfg: SignDecompositionConfig | None = None,
) -> dict[str, list[tuple[Hashable, Hashable]]]:
    cfg = cfg or SignDecompositionConfig()
    seen: set[tuple[Hashable, Hashable]] = set()
    pos: list[tuple[Hashable, Hashable]] = []
    neg: list[tuple[Hashable, Hashable]] = []
    zero: list[tuple[Hashable, Hashable]] = []
    for (u, v), kappa in edge_curvatures.items():
        key = (u, v) if u <= v else (v, u)
        if key in seen:
            continue
        seen.add(key)
        if not np.isfinite(kappa):
            continue
        if kappa > cfg.kappa_plus:
            pos.append(key)
        elif kappa < cfg.kappa_minus:
            neg.append(key)
        else:
            zero.append(key)
    return {"positive": pos, "negative": neg, "zero": zero}


def kappa_pos_mean_trace(
    full_curvatures: list[dict[tuple[Hashable, Hashable], float]],
    cfg: SignDecompositionConfig | None = None,
) -> np.ndarray:
    cfg = cfg or SignDecompositionConfig()
    trace = np.full(len(full_curvatures), np.nan, dtype=np.float64)
    for t, kdict in enumerate(full_curvatures):
        if not kdict:
            continue
        seen: set[tuple[Hashable, Hashable]] = set()
        pos_vals: list[float] = []
        for (u, v), kappa in kdict.items():
            key = (u, v) if u <= v else (v, u)
            if key in seen or not np.isfinite(kappa):
                continue
            seen.add(key)
            if kappa > cfg.kappa_plus:
                pos_vals.append(float(kappa))
        if pos_vals:
            trace[t] = float(np.mean(pos_vals))
    return trace


def beta_minus_trace(
    full_curvatures: list[dict[tuple[Hashable, Hashable], float]],
    cfg: SignDecompositionConfig | None = None,
) -> np.ndarray:
    cfg = cfg or SignDecompositionConfig()
    trace = np.full(len(full_curvatures), np.nan, dtype=np.float64)
    for t, kdict in enumerate(full_curvatures):
        if not kdict:
            continue
        seen: set[tuple[Hashable, Hashable]] = set()
        kappas: list[float] = []
        for (u, v), kappa in kdict.items():
            key = (u, v) if u <= v else (v, u)
            if key in seen or not np.isfinite(kappa):
                continue
            seen.add(key)
            kappas.append(float(kappa))
        if kappas:
            arr = np.asarray(kappas)
            trace[t] = float(np.mean(arr < cfg.kappa_minus))
    return trace
