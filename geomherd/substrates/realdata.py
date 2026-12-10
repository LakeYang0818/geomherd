
"""Real-data substrate: replay on-chain wallet actions as an agent action stream.

Contract (confirmed against the repo dump):
    simulate(...) -> SubstrateOutput(
        actions=(T, N) int,          # 0 = no action; small integer codes otherwise
        order_parameter=(T,) float,  # in [0,1]; first crossing > theta defines event_t
        prices=(T, n_assets) float,  # optional; only price-graph baselines read this
    )

Design decisions (deliberate, see README_DROP.md):
  1. agent == tx_from EOA, not the pool event's `buyer` (routers collapse the graph).
  2. order_parameter is derived from the EXTERNAL price series, never from actions
     or the pool's own spot price -> "curvature leads price" cannot be circular.
  3. action codes are small ints encoding (direction, magnitude tercile) so the
     `coactive_agreement` edge semantic has something to agree *on*.

INTEGRATION POINTS are marked with `# >>> INTEGRATE`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# >>> INTEGRATE: adjust to the real import path in your repo.
try:
    from geomherd.substrates.base import SubstrateOutput  # type: ignore
except Exception:  # pragma: no cover - standalone/dev fallback
    @dataclass
    class SubstrateOutput:  # minimal stand-in matching the confirmed contract
        actions: np.ndarray
        order_parameter: np.ndarray
        prices: Optional[np.ndarray] = None
        returns: Optional[np.ndarray] = None
        meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Action encoding
# --------------------------------------------------------------------------
# 0 = no action (must stay 0: the geometry pass treats 0 as "inactive")
# 1..3 = SELL-USDC pressure  (usdc_in  -> agent dumping USDC into the pool), small/med/large
# 4..6 = BUY-USDC  pressure  (usdc_out -> agent pulling USDC out of the pool), small/med/large
# 7    = liquidity add
# 8    = liquidity remove (balanced)
# 9    = liquidity remove (imbalanced / single-sided)  <- the classic stress tell
ACTION_NONE = 0
N_ACTION_CODES = 10


@dataclass
class RealDataConfig:
    """All knobs that affect the cache key."""

    actions_csv: str
    prices_csv: str
    # temporal
    bucket_minutes: int = 10
    start_utc: Optional[str] = None
    end_utc: Optional[str] = None
    # agent universe
    min_actions_per_agent: int = 3
    max_agents: int = 400
    # order parameter (external-price driven)
    peg_asset: str = "usdc_usd"
    peg_target: float = 1.0
    depeg_full_scale_bps: float = 100.0   # deviation mapping to order_parameter == 1.0
    op_smooth_buckets: int = 3
    # magnitude terciles computed on log10(amount_usd)
    magnitude_quantiles: Sequence[float] = (0.33, 0.67)

    def cache_key(self) -> str:
        payload = "|".join(
            str(x)
            for x in (
                Path(self.actions_csv).name,
                Path(self.prices_csv).name,
                self.bucket_minutes,
                self.start_utc,
                self.end_utc,
                self.min_actions_per_agent,
                self.max_agents,
                self.peg_asset,
                self.peg_target,
                self.depeg_full_scale_bps,
                self.op_smooth_buckets,
                tuple(self.magnitude_quantiles),
            )
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

REQUIRED_ACTION_COLS = {
    "block_time",
    "wallet",
    "event_type",
}


def _read_actions(cfg: RealDataConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.actions_csv)
    df.columns = [c.strip().lower() for c in df.columns]

    missing = REQUIRED_ACTION_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"{cfg.actions_csv} missing required columns: {sorted(missing)}. "
            f"Found: {sorted(df.columns)}"
        )

    df["block_time"] = pd.to_datetime(df["block_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["block_time", "wallet"])

    if cfg.start_utc:
        df = df[df["block_time"] >= pd.Timestamp(cfg.start_utc, tz="UTC")]
    if cfg.end_utc:
        df = df[df["block_time"] < pd.Timestamp(cfg.end_utc, tz="UTC")]

    if df.empty:
        raise ValueError("No action rows survive the time filter; check start_utc/end_utc.")

    for opt in ("token_in", "token_out", "amount_in", "amount_out", "amount_usd"):
        if opt not in df.columns:
            df[opt] = np.nan

    df["wallet"] = df["wallet"].astype(str).str.lower().str.strip()
    df["event_type"] = df["event_type"].astype(str).str.lower().str.strip()
    return df.sort_values("block_time").reset_index(drop=True)


def _read_prices(cfg: RealDataConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.prices_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = "time" if "time" in df.columns else df.columns[0]
    df[tcol] = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    df = df.dropna(subset=[tcol]).rename(columns={tcol: "time"})
    if cfg.peg_asset not in df.columns:
        raise ValueError(
            f"{cfg.prices_csv} has no column '{cfg.peg_asset}'. Found: {sorted(df.columns)}"
        )
    return df.sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------
# Encoding helpers
# --------------------------------------------------------------------------

def _is_usdc(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.upper().str.strip()
    return s.str.contains("USDC") | s.str.startswith("1")  # index 1 == USDC in 3pool


def _direction_code(row) -> int:
    """Base code before magnitude: 1 = sell-USDC-into-pool, 4 = buy-USDC-out-of-pool."""
    ti, to = str(row.get("token_in", "")).upper(), str(row.get("token_out", "")).upper()
    tin_usdc = ("USDC" in ti) or (ti.strip() == "1")
    tout_usdc = ("USDC" in to) or (to.strip() == "1")
    if tin_usdc and not tout_usdc:
        return 1  # dumping USDC
    if tout_usdc and not tin_usdc:
        return 4  # acquiring USDC
    return 1      # ambiguous swap -> treat as generic flow, magnitude still informative


def _encode_actions(df: pd.DataFrame, cfg: RealDataConfig) -> pd.Series:
    amt = pd.to_numeric(df.get("amount_usd"), errors="coerce")
    if amt.isna().all():
        amt = pd.to_numeric(df.get("amount_in"), errors="coerce")
    amt = amt.fillna(amt.median() if np.isfinite(amt.median()) else 1.0).clip(lower=1.0)
    logamt = np.log10(amt)

    qlo, qhi = np.nanquantile(logamt, cfg.magnitude_quantiles[0]), np.nanquantile(
        logamt, cfg.magnitude_quantiles[1]
    )
    tercile = np.where(logamt <= qlo, 0, np.where(logamt <= qhi, 1, 2))

    codes = np.zeros(len(df), dtype=int)
    et = df["event_type"].values
    for i in range(len(df)):
        e = et[i]
        if e in ("swap", "tokenexchange", "token_exchange", "exchange"):
            codes[i] = _direction_code(df.iloc[i]) + int(tercile[i])
        elif e in ("add", "addliquidity", "add_liquidity"):
            codes[i] = 7
        elif e in ("remove", "removeliquidity", "remove_liquidity"):
            codes[i] = 8
        elif "imbalance" in e or "one" in e:
            codes[i] = 9
        else:
            codes[i] = _direction_code(df.iloc[i]) + int(tercile[i])
    return pd.Series(codes, index=df.index)


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------

def load_realdata(cfg: RealDataConfig) -> SubstrateOutput:
    acts = _read_actions(cfg)
    px = _read_prices(cfg)

    acts["code"] = _encode_actions(acts, cfg)

    # --- time grid -------------------------------------------------------
    freq = f"{cfg.bucket_minutes}min"
    t0 = acts["block_time"].min().floor(freq)
    t1 = acts["block_time"].max().ceil(freq)
    grid = pd.date_range(t0, t1, freq=freq, tz="UTC")
    T = len(grid) - 1
    if T < 20:
        raise ValueError(f"Only {T} buckets; widen the window or shrink bucket_minutes.")

    acts["bucket"] = pd.cut(
        acts["block_time"], bins=grid, labels=False, right=False, include_lowest=True
    )
    acts = acts.dropna(subset=["bucket"])
    acts["bucket"] = acts["bucket"].astype(int)

    # --- agent universe --------------------------------------------------
    counts = acts["wallet"].value_counts()
    keep = counts[counts >= cfg.min_actions_per_agent]
    keep = keep.iloc[: cfg.max_agents]
    agents = list(keep.index)
    if len(agents) < 10:
        raise ValueError(
            f"Only {len(agents)} agents clear min_actions_per_agent="
            f"{cfg.min_actions_per_agent}. Lower it or widen the window."
        )
    aidx = {a: i for i, a in enumerate(agents)}
    N = len(agents)

    sub = acts[acts["wallet"].isin(aidx)]

    # --- actions matrix: last (largest-magnitude) code wins per bucket ----
    A = np.zeros((T, N), dtype=int)
    order = sub.sort_values("code")  # larger code = larger magnitude within a direction
    for w, b, c in zip(order["wallet"].values, order["bucket"].values, order["code"].values):
        A[b, aidx[w]] = c

    # --- order parameter from EXTERNAL price -----------------------------
    p = px.set_index("time")[cfg.peg_asset].astype(float)
    centers = grid[:-1] + pd.Timedelta(minutes=cfg.bucket_minutes / 2)
    p_on_grid = p.reindex(p.index.union(centers)).interpolate("time").reindex(centers)
    p_on_grid = p_on_grid.ffill().bfill()

    dev_bps = (cfg.peg_target - p_on_grid.values) / cfg.peg_target * 1e4
    op = np.clip(dev_bps / cfg.depeg_full_scale_bps, 0.0, 1.0)
    if cfg.op_smooth_buckets > 1:
        # CAUSAL (trailing) smoothing only. A centered/'same' convolution lets
        # future price information leak backwards into earlier buckets, which
        # would silently INFLATE every reported lead. Do not change this to
        # mode='same' without re-deriving the lead claim.
        op = (
            pd.Series(op)
            .rolling(cfg.op_smooth_buckets, min_periods=1)
            .mean()
            .to_numpy()
        )
    op = np.clip(op, 0.0, 1.0)

    # --- external price panel for the price-graph baseline ---------------
    price_cols = [c for c in ("usdc_usd", "usdt_usd", "dai_usd") if c in px.columns]
    P = np.column_stack(
        [
            px.set_index("time")[c]
            .astype(float)
            .reindex(px.set_index("time").index.union(centers))
            .interpolate("time")
            .reindex(centers)
            .ffill()
            .bfill()
            .values
            for c in price_cols
        ]
    ) if price_cols else None

    meta = {
        "source": "onchain_curve_3pool",
        "cache_key": cfg.cache_key(),
        "n_agents": N,
        "n_buckets": T,
        "bucket_minutes": cfg.bucket_minutes,
        "t_start": str(grid[0]),
        "t_end": str(grid[-1]),
        "bucket_centers": [str(c) for c in centers],
        "price_cols": price_cols,
        "action_density": float((A != ACTION_NONE).mean()),
        "n_raw_rows": int(len(acts)),
    }

    return SubstrateOutput(
        actions=A,
        order_parameter=op.astype(float),
        prices=P,
        meta=meta,
    )


# This loader is not wired into the substrate dispatcher in
# geomherd/pipelines/trajectory.py, because the holdings panel it reads is not part
# of the repository. With the panel in place, the dispatcher would call:
#
#     elif name == "realdata":
#         from geomherd.substrates.realdata import RealDataConfig, load_realdata
#         return load_realdata(RealDataConfig(**params))



