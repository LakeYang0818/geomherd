
"""Fetch EXTERNAL stablecoin prices from Binance klines (keyless, deep history).

External is the whole point: the price baseline and the de-peg label must come
from OFF the pool. A large 3pool swap mechanically moves Curve's own spot, so
using pool spot makes "actions lead price" partly circular. Binance USDC/USDT
does not move when someone swaps on Curve 3pool.

Binance klines: no API key, 1000 bars/request, full 2023 history. We page
through the window so any bar count is covered. USDC is priced in USDT (the
deepest external USDC book); USDT ~ $1 off-pool during SVB, so USDC/USDT IS
the USDC de-peg as seen externally.

    python tools/fetch_binance_prices.py \
        --start 2023-03-08 --end 2023-03-13 --interval 5m \
        --out data/onchain/prices_external.csv

Schema written (matches geomherd/substrates/realdata.py):
    time, usdc_usd [, dai_usd], usdt_usd
Only usdc_usd is required by the substrate (peg asset). usdt_usd is filled as
the constant ~1.0 numeraire reference. dai_usd is included if available but is
optional; a missing pair is skipped, not fatal.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import pandas as pd
import requests

KLINES = "https://api.binance.com/api/v3/klines"

# usdc_usd is the peg signal (required). dai_usd is an optional panel extra.
PAIRS = {
    "usdc_usd": "USDCUSDT",
    "dai_usd":  "DAIUSDT",
}

def fetch_pair(symbol: str, start: str, end: str, interval: str = "5m") -> pd.DataFrame:
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    t1 = int(pd.Timestamp(end,   tz="UTC").timestamp() * 1000)
    rows = []
    cur = t0
    while cur < t1:
        r = requests.get(KLINES, params={
            "symbol": symbol, "interval": interval,
            "startTime": cur, "endTime": t1, "limit": 1000,
        }, timeout=60)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        last_open = batch[-1][0]
        nxt = last_open + 1
        if nxt <= cur:      # no progress -> stop
            break
        cur = nxt
        if len(batch) < 1000:
            break
        time.sleep(0.2)     # be polite; no key needed
    if not rows:
        raise SystemExit(f"Binance returned nothing for {symbol} in range")
    df = pd.DataFrame(rows, columns=[
        "open_ms","o","h","l","c","v","close_ms","qv","n","tb","tq","ig"])
    df["time"] = pd.to_datetime(df["open_ms"], unit="ms", utc=True)
    df = df[(df["time"] >= pd.Timestamp(start, tz="UTC")) &
            (df["time"] <  pd.Timestamp(end,   tz="UTC"))]
    return df.set_index("time")[["c"]].astype(float)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-03-08")
    ap.add_argument("--end",   default="2023-03-13")
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--out",   default="data/onchain/prices_external.csv")
    a = ap.parse_args()

    print(f"fetching binance klines {a.start} -> {a.end} @ {a.interval}")
    frames = {}
    for col, sym in PAIRS.items():
        try:
            s = fetch_pair(sym, a.start, a.end, a.interval)
        except SystemExit as e:
            print(f"  skip {col} ({sym}): {e}")
            continue
        s.columns = [col]
        frames[col] = s
        print(f"  {col} ({sym}): {len(s)} bars, "
              f"min={float(s[col].min()):.4f} max={float(s[col].max()):.4f}")

    if "usdc_usd" not in frames:
        raise SystemExit("usdc_usd (the peg asset) failed to fetch; cannot proceed")

    df = pd.concat(frames.values(), axis=1).interpolate().dropna(how="all")
    # USDT is the numeraire (~$1 off-pool during SVB); fill usdt_usd as the
    # stable reference so the price-graph baseline panel is complete. Not the
    # peg label, so exact USDT/USD is not critical.
    df["usdt_usd"] = 1.0
    keep = [c for c in ("usdc_usd", "usdt_usd", "dai_usd") if c in df.columns]
    df = df[keep].reset_index()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {out}  rows={len(df)}  cols={list(df.columns)}")
    print(f"usdc_usd min = {df['usdc_usd'].min():.4f}  "
          f"(real SVB de-peg; Binance USDC/USDT bottomed ~0.907)")


