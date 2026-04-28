"""
04_real_saturation_calibration.py  (v2)
========================================

Real-market agent-saturation headline pipeline:

1. Resolve symbols via :data:`geom_herd.data.crypto_tokens.TOKENS`.
2. Hourly Binance USDT spot klines (public, no key).
3. Nansen hourly agent-labeled flow share ``phi``.
4. Coinglass large liquidations (adapter v4).
5. Rolling cross-token correlation graph + ORC (``cross_token_orc``) and the
   five-channel geo vector from ``curvature_features``.
6. Parquet (for ``05_ews_liquidation_auc.py``) + scatter figure.

Env (repo-root ``.env``):

    NANSEN_API_KEY
    COINGLASS_API_KEY
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from geom_herd.data.base import AdapterMode
from geom_herd.data.binance_spot import fetch_hourly_klines_usdt
from geom_herd.data.cache import DiskCache
from geom_herd.data.coinglass import CoinglassAdapter
from geom_herd.data.crypto_tokens import TOKENS
from geom_herd.data.nansen import NansenClient
from geom_herd.geometry.geo_pipeline import geo_vector_from_window


def load_env(env_path: str = ".env") -> Dict[str, str]:
    env: Dict[str, str] = {}
    p = Path(env_path)
    if not p.exists():
        return env
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip("'").strip('"')
        key = k.strip()
        env[key] = v
        os.environ.setdefault(key, v)
    return env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-market saturation calibration (v2).")
    p.add_argument("--universe", nargs="+", default=sorted(TOKENS.keys()))
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--corr-window", type=int, default=24)
    p.add_argument("--min-liq-usd", type=float, default=5_000_000.0)
    p.add_argument("--out", type=str, default="results/real_saturation.parquet")
    p.add_argument("--fig", type=str, default="results/real_saturation.pdf")
    p.add_argument("--top-k-neighbors", type=int, default=4)
    p.add_argument(
        "--coinglass-mode",
        default="CACHE_FIRST",
        choices=["LIVE", "CACHE_FIRST", "CACHE_ONLY", "DRY_RUN"],
    )
    p.add_argument("--venue", default="Binance", help="Coinglass perp venue label.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    load_env(".env")
    for v in ("NANSEN_API_KEY", "COINGLASS_API_KEY"):
        if not os.environ.get(v, "").strip():
            raise SystemExit(f"{v} missing (populate .env)")

    t1 = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    t0 = t1 - timedelta(days=args.days)
    print(f"window: {t0.isoformat()} -> {t1.isoformat()} ({args.days} d)")
    print(f"universe: {args.universe}")

    prices: Dict[str, np.ndarray] = {}
    for sym in args.universe:
        if sym not in TOKENS:
            print(f"[skip] {sym}: not in TOKENS table")
            continue
        kl = fetch_hourly_klines_usdt(sym, t0, t1)
        if kl.shape[0] < args.corr_window + 2:
            print(f"[skip] {sym}: only {kl.shape[0]} klines")
            continue
        prices[sym] = kl
        print(f"[price] {sym}: {kl.shape[0]} hourly bars")
    if len(prices) < 4:
        raise SystemExit(f"need >= 4 tokens with prices; got {list(prices)}")

    syms = sorted(prices.keys())
    hour_sets = [set(prices[s][:, 0].astype(np.int64).tolist()) for s in syms]
    hours = sorted(set.intersection(*hour_sets))
    hours_arr = np.asarray(hours, dtype=np.int64)

    def _closes(sym: str) -> np.ndarray:
        k = prices[sym]
        lookup = {int(k[i, 0]): float(k[i, 2]) for i in range(k.shape[0])}
        return np.asarray([lookup[int(h)] for h in hours_arr], dtype=np.float64)

    closes = np.stack([_closes(s) for s in syms], axis=1)
    returns = np.zeros_like(closes)
    returns[1:] = np.diff(np.log(closes), axis=0)
    print(f"aligned: T={returns.shape[0]}  N={returns.shape[1]}  syms={syms}")

    nansen = NansenClient(api_key=os.environ["NANSEN_API_KEY"].strip())
    phi_by_sym: Dict[str, Dict[int, float]] = {}
    for sym in syms:
        meta = TOKENS[sym]
        phi_by_sym[sym] = nansen.agent_fraction_series(
            meta["chain"], meta["address"], t0, t1
        )
        print(f"[nansen] {sym}: {len(phi_by_sym[sym])} hourly windows")

    mode = AdapterMode[args.coinglass_mode]
    cg = CoinglassAdapter(cache=DiskCache(), mode=mode)
    liq_by_sym: Dict[str, List[Dict[str, Any]]] = {s: [] for s in syms}
    for sym in syms:
        try:
            rows = cg.liquidation_history(
                sym,
                interval="1h",
                start=t0,
                end=t1,
                venue=args.venue,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[coinglass] {sym}: {e}")
            continue
        for row in rows:
            total = float(row.long_liqs_usd + row.short_liqs_usd)
            if total < args.min_liq_usd:
                continue
            liq_by_sym[sym].append(
                {"symbol": sym, "t_unix": int(row.timestamp.timestamp()), "usd": total}
            )
    print(f"[coinglass] {sum(len(v) for v in liq_by_sym.values())} large liq events")

    hour_sec = (hours_arr // 1000).astype(np.int64)
    feat_rows: List[Dict[str, Any]] = []

    for tt in range(args.corr_window, returns.shape[0]):
        win = returns[tt - args.corr_window : tt]
        geo = geo_vector_from_window(
            win,
            top_k_per_node=args.top_k_neighbors,
            force_proxy=False,
        )
        h_unix = int(hour_sec[tt])
        phis = [phi_by_sym[s].get(h_unix, float("nan")) for s in syms]
        mean_phi = float(np.nanmean(np.asarray(phis, dtype=np.float64)))

        liq_next24 = False
        for s in syms:
            for e in liq_by_sym[s]:
                dt_sec = e["t_unix"] - h_unix
                if 0 < dt_sec <= 24 * 3600:
                    liq_next24 = True
                    break
            if liq_next24:
                break

        feat_rows.append(
            {
                "t_unix": h_unix,
                "mean_kappa": float(geo[0]),
                "q10_kappa": float(geo[1]),
                "neg_edge_fraction": float(geo[2]),
                "neckpinch": float(geo[3]),
                "v_eff": float(geo[4]),
                "mean_phi": mean_phi,
                "liq_next_24h": int(liq_next24),
            }
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    try:
        import pandas as pd

        df = pd.DataFrame(feat_rows)
        try:
            df.to_parquet(args.out)
        except Exception:
            alt = args.out.replace(".parquet", ".csv")
            df.to_csv(alt, index=False)
            print(f"[write] {len(df)} rows -> {alt}")
        else:
            print(f"[write] {len(df)} rows -> {args.out}")
    except ImportError:
        alt = args.out.replace(".parquet", ".json")
        Path(alt).write_text(json.dumps(feat_rows, indent=2), encoding="utf-8")
        print(f"[write] {len(feat_rows)} rows -> {alt}")

    try:
        import matplotlib.pyplot as plt
        import pandas as pd

        df = pd.DataFrame(feat_rows).dropna(subset=["mean_phi"])
        if len(df) == 0:
            print("[warn] figure skipped: no rows with finite mean_phi")
        else:
            _, ax = plt.subplots(figsize=(7.0, 4.2))
            sc = ax.scatter(
                df["mean_phi"],
                df["mean_kappa"],
                c=df["liq_next_24h"],
                cmap="coolwarm",
                s=16,
                alpha=0.7,
            )
            ax.set_xlabel("mean agent-volume fraction phi (Nansen labels)")
            ax.set_ylabel("kbar (Ollivier–Ricci, cross-token graph)")
            ax.set_title("Agent saturation vs. geometric herding (real data)")
            ax.grid(True, alpha=0.3)
            cb = plt.colorbar(sc, ax=ax)
            cb.set_label(f"liquidation >= ${args.min_liq_usd:,.0f} within next 24h")
            plt.tight_layout()
            Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(args.fig)
            print(f"[write] figure -> {args.fig}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] figure failed: {e}")


if __name__ == "__main__":
    main()


