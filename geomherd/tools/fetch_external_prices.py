
"""Fetch EXTERNAL stablecoin prices (CoinGecko free tier, no key).

External is the whole point: the price baseline and the de-peg label must come
from OFF the pool. A large swap mechanically moves Curve's own spot price, so
using pool spot makes "actions lead price" partly circular. It does not move
Coinbase.

    python tools/fetch_external_prices.py \
        --start 2023-03-08 --end 2023-03-13 --out data/onchain/prices_external.csv

Note: CoinGecko's free market_chart/range returns hourly granularity for
multi-day windows, which is coarser than the 10-min action buckets. That is
fine -- the loader interpolates onto the bucket grid -- but it makes the price
detector slightly LESS responsive, so treat the measured lead as conservative.
For a sharper baseline use Kraken USDCUSD OHLC (--source kraken) at 5m.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

CG = "https://api.coingecko.com/api/v3/coins/{cid}/market_chart/range"
IDS = {"usdc_usd": "usd-coin", "usdt_usd": "tether", "dai_usd": "dai"}
KRAKEN = "https://api.kraken.com/0/public/OHLC"


def from_coingecko(start: str, end: str) -> pd.DataFrame:
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp())
    t1 = int(pd.Timestamp(end, tz="UTC").timestamp())
    frames = []
    for col, cid in IDS.items():
        r = requests.get(CG.format(cid=cid),
                         params={"vs_currency": "usd", "from": t0, "to": t1},
                         timeout=60)
        r.raise_for_status()
        pr = r.json().get("prices", [])
        if not pr:
            raise SystemExit(f"no prices returned for {cid}; window may be too old for the free tier")
        s = pd.DataFrame(pr, columns=["ms", col])
        s["time"] = pd.to_datetime(s["ms"], unit="ms", utc=True)
        frames.append(s.set_index("time")[[col]])
        print(f"  {col}: {len(s)} points")
        time.sleep(2.5)  # free-tier rate limit
    return pd.concat(frames, axis=1).interpolate().reset_index()


def from_kraken(start: str, end: str, interval: int = 5) -> pd.DataFrame:
    since = int(pd.Timestamp(start, tz="UTC").timestamp())
    r = requests.get(KRAKEN, params={"pair": "USDCUSD", "interval": interval,
                                     "since": since}, timeout=60)
    r.raise_for_status()
    res = r.json()["result"]
    key = [k for k in res if k != "last"][0]
    df = pd.DataFrame(res[key], columns=["t", "o", "h", "l", "c", "vwap", "vol", "n"])
    df["time"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df["usdc_usd"] = df["c"].astype(float)
    df = df[(df["time"] >= pd.Timestamp(start, tz="UTC")) &
            (df["time"] < pd.Timestamp(end, tz="UTC"))]
    print(f"  usdc_usd (kraken {interval}m): {len(df)} points")
    if df.empty:
        raise SystemExit("Kraken returned nothing in range; its OHLC history is limited. Use CoinGecko.")
    return df[["time", "usdc_usd"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-03-08")
    ap.add_argument("--end", default="2023-03-13")
    ap.add_argument("--source", choices=["coingecko", "kraken"], default="coingecko")
    ap.add_argument("--out", default="data/onchain/prices_external.csv")
    a = ap.parse_args()

    print(f"fetching {a.source} {a.start} -> {a.end}")
    df = from_coingecko(a.start, a.end) if a.source == "coingecko" else from_kraken(a.start, a.end)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {out}  rows={len(df)}")
    print(f"usdc_usd min = {df['usdc_usd'].min():.4f}  (real SVB de-peg bottomed near 0.87)")



