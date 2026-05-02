"""
common/forecasting/conditioning.py — Builds conditioning channel
trajectories for the §4.3 AdaLN-Zero forecasting head.

For each diagnostic / baseline, we need to convert raw outputs (per-snap-time
scalars or vectors) into a per-step conditioning vector aligned with the
token sequence.

Naming convention:
  build_<channel>_conditioning(...)  →  (T_returns, cond_dim) float32

T_returns = T - 1 because returns/tokens are differenced once.

The 9 conditioning channels for §4.3 Table 2:

  (a) GeomHerd triplet            → cond_dim=3  (κ̄_OR, τ_sing, V_eff)
  (b) CSAD                        → cond_dim=1
  (c) Gong-Laplacian-CSAD         → cond_dim=2  (CSAD, Laplacian-energy)
  (d) Sandhu-Samal Forman-Ricci   → cond_dim=1
  (e) Bury-DL-EWS                 → cond_dim=1  (or k for k-class softmax embedding)
  (f) Persistent-homology         → cond_dim=2  (PD-L1 norm, longest-bar lifetime)
  (g) Tessera 2026 AA-MI          → cond_dim=1
  (h) Srinivasan ORC neckpinch    → cond_dim=2  (κ̄_corr, κ_p_corr)
  (i) No conditioning             → cond_dim=0

All builders return float32 arrays with NaN→0 fallback so the AdaLN-Zero
head doesn't get NaN gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# Helper: align snapshot trajectory to per-step trajectory
# =============================================================================


def align_snapshots_to_per_step(
    snap_times: np.ndarray,
    snap_values: np.ndarray,
    T_per_step: int,
    fill: str = "ffill",
) -> np.ndarray:
    """Align a (snap_times, snap_values) trajectory to a T-length per-step
    grid using forward-fill (or 'zero' / 'last' / 'linear').

    Parameters
    ----------
    snap_times : (T_snap,) int — typically 0, 50, 100, ...
    snap_values : (T_snap,) or (T_snap, F) float
    T_per_step : int
    fill : str
        'ffill'  — forward-fill; before first snap, use first value
        'zero'   — fill missing with 0
        'linear' — linear interpolation between snaps
        'nan'    — leave NaN (caller deals with them)

    Returns
    -------
    out : (T_per_step,) or (T_per_step, F) float32
    """
    snap_times = np.asarray(snap_times, dtype=int)
    snap_values = np.asarray(snap_values, dtype=np.float32)
    is_1d = (snap_values.ndim == 1)
    if is_1d:
        snap_values = snap_values[:, None]
    F = snap_values.shape[1]

    out = np.full((T_per_step, F), np.nan, dtype=np.float32)
    for st, sv in zip(snap_times, snap_values):
        if 0 <= st < T_per_step:
            out[st] = sv

    if fill == "ffill":
        # Forward-fill within each feature column
        for f in range(F):
            col = out[:, f]
            valid = ~np.isnan(col)
            if not valid.any():
                col[:] = 0.0
                continue
            # Backfill: any NaNs before the first valid entry → first valid
            first_valid = np.argmax(valid)
            col[:first_valid] = col[first_valid]
            # Forward-fill the rest
            for t in range(first_valid + 1, len(col)):
                if np.isnan(col[t]):
                    col[t] = col[t - 1]
            out[:, f] = col
    elif fill == "zero":
        np.nan_to_num(out, copy=False, nan=0.0)
    elif fill == "linear":
        for f in range(F):
            col = out[:, f]
            valid = ~np.isnan(col)
            if not valid.any():
                col[:] = 0.0
                continue
            t_idx = np.arange(len(col))
            col[~valid] = np.interp(t_idx[~valid], t_idx[valid], col[valid])
            out[:, f] = col
    elif fill == "nan":
        pass
    else:
        raise ValueError(f"Unknown fill mode: {fill}")

    if is_1d:
        out = out[:, 0]
    return out


# =============================================================================
# (i) No-conditioning baseline
# =============================================================================


def build_none_conditioning(T_returns: int) -> Optional[np.ndarray]:
    """Returns None — interpreted by AdaLNForecaster as 'no condition'.
    cond_dim must be set to 0 in the matching AdaLNHeadConfig."""
    return None


# =============================================================================
# (a) GeomHerd triplet conditioning
# =============================================================================


def build_geomherd_conditioning(
    snap_times: np.ndarray,
    kappa_bar: np.ndarray,
    tau_sing: np.ndarray,
    v_eff: np.ndarray,
    T_returns: int,
    fill: str = "ffill",
    normalize: bool = True,
) -> np.ndarray:
    """Build (T, 3) conditioning from GeomHerd triplet.

    Parameters
    ----------
    snap_times : (T_snap,) int
    kappa_bar  : (T_snap,) float — agent-graph mean Ollivier-Ricci curvature
    tau_sing   : (T_snap,) float — first-hitting time (use np.inf for "no
                 neckpinch detected")
    v_eff      : (T_snap,) float — codebook utilization entropy
    T_returns  : int — length of the per-step token sequence
    normalize  : if True, z-score each channel using the snap_values
    """
    snap_times = np.asarray(snap_times, dtype=int)
    kb = np.asarray(kappa_bar, dtype=np.float32)
    ts = np.asarray(tau_sing, dtype=np.float32)
    ve = np.asarray(v_eff, dtype=np.float32)

    # τ_sing can have +inf (no detection); convert to a finite "saturated"
    # signal: use the trajectory max + a margin, or fallback constant.
    finite_ts = ts[np.isfinite(ts)]
    if len(finite_ts) > 0:
        sat = float(finite_ts.max() * 1.1) + 1.0
    else:
        sat = 100.0
    ts = np.where(np.isfinite(ts), ts, sat)

    triplet = np.stack([kb, ts, ve], axis=-1)  # (T_snap, 3)

    if normalize:
        means = np.nanmean(triplet, axis=0, keepdims=True)
        stds = np.nanstd(triplet, axis=0, keepdims=True) + 1e-6
        triplet = (triplet - means) / stds

    return align_snapshots_to_per_step(snap_times, triplet, T_returns, fill=fill)


# =============================================================================
# (b) CSAD conditioning
# =============================================================================


def build_csad_conditioning(
    csad_per_step: np.ndarray, T_returns: int, normalize: bool = True,
) -> np.ndarray:
    """Build (T, 1) conditioning from CSAD time series.

    Parameters
    ----------
    csad_per_step : (T,) float — already per-step (CSAD is computed on
                    every-step return cross-section)
    T_returns     : int
    """
    arr = np.asarray(csad_per_step, dtype=np.float32)
    if len(arr) > T_returns:
        arr = arr[:T_returns]
    elif len(arr) < T_returns:
        pad = np.full(T_returns - len(arr), arr[-1] if len(arr) else 0.0,
                       dtype=np.float32)
        arr = np.concatenate([arr, pad])
    if normalize:
        m, s = float(np.nanmean(arr)), float(np.nanstd(arr) + 1e-6)
        arr = (arr - m) / s
    return arr.reshape(-1, 1)


# =============================================================================
# (c) Gong-Laplacian-CSAD
# =============================================================================


def build_gong2023_conditioning(
    csad_per_step: np.ndarray,
    snap_times: np.ndarray, laplacian_energy: np.ndarray,
    T_returns: int, normalize: bool = True,
) -> np.ndarray:
    """Build (T, 2) — CSAD + Laplacian energy from correlation graph."""
    csad_aligned = build_csad_conditioning(csad_per_step, T_returns,
                                             normalize=normalize)
    le = align_snapshots_to_per_step(snap_times,
                                       np.asarray(laplacian_energy, np.float32),
                                       T_returns, fill="ffill")
    if normalize:
        m, s = float(np.nanmean(le)), float(np.nanstd(le) + 1e-6)
        le = (le - m) / s
    return np.stack([csad_aligned[:, 0], le], axis=-1)


# =============================================================================
# (d) Sandhu-Samal Forman-Ricci on correlation graph
# =============================================================================


def build_sandhu_conditioning(
    snap_times: np.ndarray, forman_curvature: np.ndarray,
    T_returns: int, normalize: bool = True,
) -> np.ndarray:
    """Build (T, 1) — Forman-Ricci mean curvature on correlation graph."""
    fc = align_snapshots_to_per_step(
        snap_times, np.asarray(forman_curvature, np.float32),
        T_returns, fill="ffill")
    if normalize:
        m, s = float(np.nanmean(fc)), float(np.nanstd(fc) + 1e-6)
        fc = (fc - m) / s
    return fc.reshape(-1, 1)


# =============================================================================
# (e) Bury-DL-EWS embedding
# =============================================================================


def build_bury_conditioning(
    bury_score_per_step: np.ndarray, T_returns: int, normalize: bool = True,
) -> np.ndarray:
    """Build (T, 1) from Bury 2021 DL-EWS classifier soft score."""
    arr = np.asarray(bury_score_per_step, dtype=np.float32)
    if len(arr) > T_returns:
        arr = arr[:T_returns]
    elif len(arr) < T_returns:
        pad = np.full(T_returns - len(arr), arr[-1] if len(arr) else 0.5,
                       dtype=np.float32)
        arr = np.concatenate([arr, pad])
    if normalize:
        m, s = float(np.nanmean(arr)), float(np.nanstd(arr) + 1e-6)
        arr = (arr - m) / s
    return arr.reshape(-1, 1)


# =============================================================================
# (f) Persistent homology
# =============================================================================


def build_persistent_homology_conditioning(
    snap_times: np.ndarray,
    pd_l1_norm: np.ndarray,
    longest_lifetime: np.ndarray,
    T_returns: int, normalize: bool = True,
) -> np.ndarray:
    """Build (T, 2) — persistence diagram L1 norm + longest-bar lifetime."""
    pd = align_snapshots_to_per_step(
        snap_times, np.asarray(pd_l1_norm, np.float32),
        T_returns, fill="ffill")
    lb = align_snapshots_to_per_step(
        snap_times, np.asarray(longest_lifetime, np.float32),
        T_returns, fill="ffill")
    if normalize:
        for arr in (pd, lb):
            m, s = float(np.nanmean(arr)), float(np.nanstd(arr) + 1e-6)
            arr -= m
            arr /= s
    return np.stack([pd, lb], axis=-1)


# =============================================================================
# (g) Tessera 2026 AA mutual information
# =============================================================================


def build_tessera2026_conditioning(
    snap_times: np.ndarray, aa_mi: np.ndarray,
    T_returns: int, normalize: bool = True,
) -> np.ndarray:
    """Build (T, 1) — action-action mutual information per Tessera 2026."""
    mi = align_snapshots_to_per_step(
        snap_times, np.asarray(aa_mi, np.float32),
        T_returns, fill="ffill")
    if normalize:
        m, s = float(np.nanmean(mi)), float(np.nanstd(mi) + 1e-6)
        mi = (mi - m) / s
    return mi.reshape(-1, 1)


# =============================================================================
# (h) Srinivasan correlation-graph neckpinch
# =============================================================================


def build_srinivasan2026_conditioning(
    snap_times: np.ndarray, kappa_bar_corr: np.ndarray,
    kappa_p_corr: np.ndarray, T_returns: int, normalize: bool = True,
) -> np.ndarray:
    """Build (T, 2) — correlation-graph mean curvature + pinch-point κ_p."""
    kb = align_snapshots_to_per_step(
        snap_times, np.asarray(kappa_bar_corr, np.float32),
        T_returns, fill="ffill")
    # κ_p_corr can have +inf (no pinch); replace with saturated value
    kp = np.asarray(kappa_p_corr, dtype=np.float32)
    finite_kp = kp[np.isfinite(kp)]
    sat = float(finite_kp.min() * 1.1) - 1.0 if len(finite_kp) > 0 else -10.0
    kp = np.where(np.isfinite(kp), kp, sat)
    kp_aligned = align_snapshots_to_per_step(snap_times, kp, T_returns,
                                              fill="ffill")
    if normalize:
        for arr in (kb, kp_aligned):
            m, s = float(np.nanmean(arr)), float(np.nanstd(arr) + 1e-6)
            arr -= m
            arr /= s
    return np.stack([kb, kp_aligned], axis=-1)


# =============================================================================
# Channel registry — used by E3_forecasting.py to dispatch
# =============================================================================


CHANNEL_DIMS: Dict[str, int] = {
    "geomherd": 3,
    "csad": 1,
    "gong2023": 2,
    "sandhu2016": 1,
    "bury2021": 1,
    "persistent_homology": 2,
    "tessera2026": 1,
    "srinivasan2026": 2,
    "none": 0,
}


# =============================================================================
# Smoke test
# =============================================================================


if __name__ == "__main__":
    print("[conditioning] smoke test")
    rng = np.random.default_rng(0)
    T = 1000
    snap_times = np.arange(0, T, 50)  # snapshots every 50 steps
    T_snap = len(snap_times)

    # Synthetic per-snap diagnostics
    kappa_bar = rng.normal(0.3, 0.1, T_snap)
    tau_sing = rng.uniform(20, 50, T_snap)
    tau_sing[T_snap // 2:] = np.inf  # half the trajectory has no neckpinch
    v_eff = rng.normal(8.0, 1.0, T_snap)

    # Build GeomHerd conditioning
    geom_cond = build_geomherd_conditioning(
        snap_times, kappa_bar, tau_sing, v_eff, T_returns=T - 1)
    print(f"   geomherd cond shape:    {geom_cond.shape}")
    print(f"   geomherd has nan:       {np.isnan(geom_cond).any()}")
    print(f"   geomherd col-0 mean:    {geom_cond[:, 0].mean():+.3f} (expect ≈0)")
    print(f"   geomherd col-0 std:     {geom_cond[:, 0].std():.3f} (expect ≈1)")
    assert geom_cond.shape == (T - 1, 3)
    assert not np.isnan(geom_cond).any()

    # Build CSAD conditioning
    csad = rng.normal(0.02, 0.005, T - 1)
    csad_cond = build_csad_conditioning(csad, T_returns=T - 1)
    print(f"   csad cond shape:        {csad_cond.shape}")
    assert csad_cond.shape == (T - 1, 1)

    # Build Srinivasan conditioning (with finite κ_p)
    kp = rng.uniform(-2, -0.1, T_snap)
    kp[:T_snap // 3] = np.inf  # early period has no pinch
    sri_cond = build_srinivasan2026_conditioning(
        snap_times, kappa_bar, kp, T_returns=T - 1)
    print(f"   srinivasan cond shape:  {sri_cond.shape}")
    assert not np.isnan(sri_cond).any()

    # Verify alignment with linear interp
    a = align_snapshots_to_per_step(
        np.array([0, 5, 10]), np.array([0.0, 1.0, 2.0]),
        T_per_step=11, fill="linear")
    expected = np.linspace(0, 2, 11)
    assert np.allclose(a, expected, atol=0.1)

    print("\n[conditioning] smoke test PASSED")
