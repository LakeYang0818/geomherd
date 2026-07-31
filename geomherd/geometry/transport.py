"""1-Wasserstein backends behind an injectable Protocol.

The exact backend is the correctness reference. POT's network simplex is used
when installed; otherwise an exact SciPy HiGHS linear program computes the same
optimum. The entropic backend is an approximation and is never the default.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def has_pot() -> bool:
    try:
        import ot  # noqa: F401
        return True
    except Exception:
        return False


class TransportBackend(Protocol):
    name: str

    def emd2(self, p: np.ndarray, q: np.ndarray, D: np.ndarray) -> float: ...


_CONSTRAINT_CACHE: dict[tuple[int, int], object] = {}


def _marginal_constraints(n: int, m: int):
    """Sparse equality-constraint matrix for an n x m transportation problem.

    Cached per shape: rebuilding this dense per edge dominated the runtime, and
    the same handful of shapes recur thousands of times per snapshot.
    """
    key = (n, m)
    A = _CONSTRAINT_CACHE.get(key)
    if A is None:
        rows = np.concatenate([np.repeat(np.arange(n), m), n + np.tile(np.arange(m), n)])
        cols = np.concatenate([np.arange(n * m), np.arange(n * m)])
        data = np.ones(2 * n * m, dtype=np.float64)
        A = sparse.csr_matrix((data, (rows, cols)), shape=(n + m, n * m))
        # Drop the last row: the marginal constraints are rank-deficient by one.
        A = A[:-1]
        if len(_CONSTRAINT_CACHE) > 512:
            _CONSTRAINT_CACHE.clear()
        _CONSTRAINT_CACHE[key] = A
    return A


def _emd2_scipy(p: np.ndarray, q: np.ndarray, D: np.ndarray) -> float:
    """Exact balanced optimal transport cost by linear programming.

    Same optimum as a network-simplex solver, so curvature stays exact on
    installs without POT.
    """
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    D = np.asarray(D, dtype=np.float64)
    n, m = p.size, q.size
    if n == 0 or m == 0:
        return 0.0
    ps, qs = p.sum(), q.sum()
    if ps <= 0 or qs <= 0:
        return 0.0
    p, q = p / ps, q / qs
    if n == 1 and m == 1:
        return float(D[0, 0])
    if n == 1:
        return float(D[0] @ q)
    if m == 1:
        return float(p @ D[:, 0])
    A = _marginal_constraints(n, m)
    b = np.concatenate([p, q])[:-1]
    res = linprog(D.ravel(), A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"transport LP failed: {res.message}")
    return float(res.fun)


def _lse(A: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(A, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    return (mx + np.log(np.sum(np.exp(A - mx), axis=axis, keepdims=True))).squeeze(axis)


def _sinkhorn2_numpy(p, q, D, reg: float = 0.1, max_iter: int = 200, tol: float = 1e-9) -> float:
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    D = np.asarray(D, dtype=np.float64)
    if p.size == 0 or q.size == 0:
        return 0.0
    p, q = p / p.sum(), q / q.sum()
    logp, logq = np.log(np.maximum(p, 1e-300)), np.log(np.maximum(q, 1e-300))
    M = -D / reg
    f = np.zeros(p.size)
    g = np.zeros(q.size)
    for _ in range(max_iter):
        f_prev = f
        f = reg * (logp - _lse(M + g[None, :] / reg, axis=1))
        g = reg * (logq - _lse(M + f[:, None] / reg, axis=0))
        if np.max(np.abs(f - f_prev)) < tol:
            break
    G = np.exp(M + f[:, None] / reg + g[None, :] / reg)
    return float((G * D).sum())


class ExactTransportBackend:
    name = "exact"

    def emd2(self, p, q, D) -> float:
        if has_pot():
            import ot
            p = np.ascontiguousarray(np.asarray(p, dtype=np.float64).ravel())
            q = np.ascontiguousarray(np.asarray(q, dtype=np.float64).ravel())
            p, q = p / p.sum(), q / q.sum()
            return float(ot.emd2(p, q, np.ascontiguousarray(D, dtype=np.float64)))
        return _emd2_scipy(p, q, D)


class SinkhornTransportBackend:
    name = "sinkhorn"

    def __init__(self, reg: float = 0.1, max_iter: int = 200):
        self.reg = float(reg)
        self.max_iter = int(max_iter)

    def emd2(self, p, q, D) -> float:
        if has_pot():
            import ot
            p = np.ascontiguousarray(np.asarray(p, dtype=np.float64).ravel())
            q = np.ascontiguousarray(np.asarray(q, dtype=np.float64).ravel())
            p, q = p / p.sum(), q / q.sum()
            return float(ot.sinkhorn2(p, q, np.ascontiguousarray(D, dtype=np.float64),
                                      self.reg, numItermax=self.max_iter))
        return _sinkhorn2_numpy(p, q, D, self.reg, self.max_iter)


def make_backend(method: str = "lp", reg: float = 0.1, max_iter: int = 200) -> TransportBackend:
    m = (method or "lp").lower()
    if m in ("lp", "exact", "emd"):
        return ExactTransportBackend()
    if m in ("sinkhorn", "entropic"):
        return SinkhornTransportBackend(reg, max_iter)
    raise ValueError(f"unknown transport method {method!r}")

