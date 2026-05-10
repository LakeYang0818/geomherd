"""Mean-field bridge between Ollivier-Ricci curvature and CSAD."""

from __future__ import annotations

import numpy as np


def csad_measure(returns: np.ndarray) -> dict[str, np.ndarray]:
    if returns.ndim != 2:
        raise ValueError(f"returns must be 2D; got shape {returns.shape}")
    market = returns.mean(axis=1, keepdims=True)
    csad = np.mean(np.abs(returns - market), axis=1)
    return {"csad": csad, "market_return": market.squeeze(-1)}


def csad_kappa_consistency(
    kappa_bar: np.ndarray,
    sigma_xi: float = 1.0,
) -> np.ndarray:
    pref = sigma_xi * np.sqrt(2.0 / np.pi)
    arg = 1.0 - np.asarray(kappa_bar, dtype=np.float64)
    arg = np.where(arg < 0, np.nan, arg)
    return pref * np.sqrt(arg)
