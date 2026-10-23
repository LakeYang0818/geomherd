
"""Fetch EXTERNAL USDC prices from Coinbase Exchange (keyless, deep history).

Binance USDCUSDT did not exist before 2023-03-11 14:00 (listed DURING the
de-peg), so it cannot serve a pre-crisis baseline. Coinbase USDC-USD predates
2023 and is external to Curve 3pool, which is what the non-circularity of
"curvature leads price" requires.

Coinbase candles: max 300 bars/request -> we page in chunks.
Response rows: [time, low, high, open, close, volume], newest-first.

    python tools/fetch_coinbase_prices.py \
        --start 2023-03-08 --end 2023-03-13 --granularity 300 \
        --out data/onchain/prices_external.csv
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import pandas as pd
import requests

BASE = "https://api.exchange.coinbase.com/products/{pid}/candles"

# usdc_usd is the peg signal (required). dai_usd optional panel extra.
PRODUCTS = {"usdc_usd": "USDC-USD", "dai_usd": "DAI-USD"}


def fetch_product(pid: str, start: str, end: str, gran: int) -> pd.DataFrame:
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC")
    step = pd.Timedelta(seconds=gran * 290)      # stay under the 300-bar cap
    rows, cur = [], t0
    while cur < t1:
        hi = min(cur + step, t1)
        r = requests.get(BASE.format(pid=pid), params={
            "start": cur.isoformat(), "end": hi.isoformat(),
            "granularity": gran}, timeout=60)
        if r.status_code != 200:
            raise SystemExit(f"{pid}: HTTP {r.status_code} {r.text[:200]}")
        batch = r.json()
        if isinstance(batch, dict):
            raise SystemExit(f"{pid}: {batch}")
        rows.extend(batch)
        cur = hi
        time.sleep(0.35)                          # public rate limit
    if not rows:
        raise SystemExit(f"Coinbase returned nothing for {pid}")
    df = pd.DataFrame(rows, columns=["t", "l", "h", "o", "c", "v"])
    df["time"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = (df.drop_duplicates("time").sort_values("time")
            .set_index("time")[["c"]].astype(float))
    return df[(df.index >= t0) & (df.index < t1)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-03-08")
    ap.add_argument("--end", default="2023-03-13")
    ap.add_argument("--granularity", type=int, default=300)   # 300s = 5m
    ap.add_argument("--out", default="data/onchain/prices_external.csv")
    a = ap.parse_args()

    print(f"fetching coinbase {a.start} -> {a.end} @ {a.granularity}s")
    frames = {}
    for col, pid in PRODUCTS.items():
        try:
            s = fetch_product(pid, a.start, a.end, a.granularity)
        except SystemExit as e:
            print(f"  skip {col} ({pid}): {e}")
            continue
        s.columns = [col]
        frames[col] = s
        print(f"  {col} ({pid}): {len(s)} bars  "
              f"first={s.index[0]}  min={float(s[col].min()):.4f}")

    if "usdc_usd" not in frames:
        raise SystemExit("usdc_usd (peg asset) failed; cannot proceed")

    df = pd.concat(frames.values(), axis=1).interpolate()
    df["usdt_usd"] = 1.0     # numeraire ref; not the peg label
    keep = [c for c in ("usdc_usd", "usdt_usd", "dai_usd") if c in df.columns]
    df = df[keep].reset_index()

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {out}  rows={len(df)}  cols={list(df.columns)}")
    print(f"span {df.time.iloc[0]} -> {df.time.iloc[-1]}")
    print(f"usdc_usd min={df.usdc_usd.min():.4f}  "
          f"pre-crisis median (before 03-10 12:00)="
          f"{df.loc[df.time < '2023-03-10 12:00','usdc_usd'].median():.4f}")


