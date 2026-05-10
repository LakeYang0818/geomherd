"""Shared pytest fixtures and synthetic-data factories."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def synthetic_actions_subcritical() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.choice([-1, 0, 1], size=(400, 20))


@pytest.fixture
def synthetic_actions_supercritical() -> np.ndarray:
    rng = np.random.default_rng(1)
    half = 200
    pre = rng.choice([-1, 0, 1], size=(half, 20))
    common = np.ones((half, 1), dtype=np.int64)
    coordinated = np.where(
        rng.random((half, 20)) < 0.85,
        np.tile(common, (1, 20)),
        rng.choice([-1, 0, 1], size=(half, 20)),
    )
    return np.concatenate([pre, coordinated], axis=0)


@pytest.fixture
def synthetic_returns_iid() -> np.ndarray:
    rng = np.random.default_rng(2)
    return rng.normal(0.0, 0.01, size=(300, 4))


@pytest.fixture
def synthetic_returns_with_break() -> np.ndarray:
    rng = np.random.default_rng(3)
    pre = rng.normal(0.0, 0.01, size=(150, 4))
    factor = rng.normal(0.0, 0.02, size=(150, 1))
    idio = rng.normal(0.0, 0.005, size=(150, 4))
    post = factor + idio
    return np.concatenate([pre, post], axis=0)


@pytest.fixture
def synthetic_prices_iid(synthetic_returns_iid: np.ndarray) -> np.ndarray:
    return 100.0 * np.exp(np.cumsum(synthetic_returns_iid, axis=0))


@pytest.fixture
def synthetic_prices_with_break(synthetic_returns_with_break: np.ndarray) -> np.ndarray:
    return 100.0 * np.exp(np.cumsum(synthetic_returns_with_break, axis=0))


@pytest.fixture
def cusum_drift_trace(rng: np.random.Generator) -> np.ndarray:
    pre = rng.normal(0.0, 1.0, size=200)
    drift = np.linspace(0.0, 5.0, 100) + rng.normal(0.0, 1.0, size=100)
    return np.concatenate([pre, drift])
