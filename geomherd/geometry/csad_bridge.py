
"""CSAD and the mean-field bridge to mean curvature.

[HEDGE -- do not upgrade] CSAD ~ sigma_xi sqrt(2/pi) (1 - kappa_bar)^(1/2) is a
dominant-order scaling identity, not a theorem: the closed-form W1 between
near-degenerate kernels has no remainder bound. It licenses the interpretation
and yields the falsifiable prediction gamma_3 < 0, which is what gets tested.
"""

from __future__ import annotations

import numpy as np


def csad(returns: np.ndarray) -> np.ndarray:
    """Cross-sectional absolute deviation per time step."""
    R = np.asarray(returns, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    rm = R.mean(axis=1, keepdims=True)
    return np.abs(R - rm).mean(axis=1)


def bridge_prediction(kappa_bar: np.ndarray, sigma_xi: float = 1.0) -> np.ndarray:
    k = np.clip(np.asarray(kappa_bar, dtype=float), None, 1.0)
    return sigma_xi * np.sqrt(2.0 / np.pi) * np.sqrt(np.maximum(1.0 - k, 0.0))



