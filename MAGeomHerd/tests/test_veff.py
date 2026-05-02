"""Unit tests for common.tokenizer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.tokenizer import effective_vocabulary, NumpyVectorQuantizer, TokenizerConfig


def test_v_eff_uniform_equals_K():
    """V_eff of a uniformly-distributed token sequence should equal K."""
    rng = np.random.default_rng(0)
    K = 16
    tokens = rng.integers(0, K, size=10_000)
    v = effective_vocabulary(tokens, n_tokens=K)
    assert abs(v - K) < 1.0    # tolerance for finite samples


def test_v_eff_collapsed_equals_one():
    """V_eff = 1 when one token dominates."""
    K = 16
    tokens = np.zeros(1000, dtype=int)
    v = effective_vocabulary(tokens, n_tokens=K)
    assert v == 1.0


def test_v_eff_two_tokens():
    """50/50 between two tokens: V_eff = 2."""
    K = 16
    tokens = np.array([0, 1] * 500)
    v = effective_vocabulary(tokens, n_tokens=K)
    assert abs(v - 2.0) < 0.1


def test_numpy_vq_quantizes():
    rng = np.random.default_rng(0)
    K, D = 8, 4
    vq = NumpyVectorQuantizer(n_embeddings=K, embedding_dim=D)
    z = rng.normal(0, 1, size=(50, D))
    z_q, idx, dist = vq.quantize(z)
    assert z_q.shape == z.shape
    assert idx.shape == (50,)
    assert idx.min() >= 0 and idx.max() < K
