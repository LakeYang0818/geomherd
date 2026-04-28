
"""
experiments/run_data_smoke.py
==============================

Path C foundation smoke — proves that the data layer is deterministic
enough to support gate G6 ("C.0 dry-run clean").

Protocol
--------
1. Create a fresh cache directory under /tmp.
2. Seed the cache by hand with synthetic funding / OI / liquidation rows
   that look like real Coinglass responses.  NO NETWORK USED.
3. Construct a CoinglassAdapter in CACHE_ONLY (dry-run) mode.
4. Call every public endpoint method on the adapter.
5. Assert that every call returns the expected typed records AND that
   the adapter did NOT attempt a network fetch (quota.network == 0).
6. Delete one cache entry and re-call; assert CacheMissError is raised.
7. Report stats and exit 0 iff every assertion holds.

Why this matters
----------------
The dry-run protocol in RUN.md §15.1 claims that once a C.0 batch has run
once in LIVE mode, subsequent DRY_RUN replays are byte-identical.  That
claim needs infrastructure-level proof — this script is that proof for
the Coinglass path.  As other adapters (Yahoo, Benzinga, Nansen, Massive)
come online, extend this script or add parallel *_smoke.py scripts.

Usage
-----
    python experiments/run_data_smoke.py              # default /tmp cache
    python experiments/run_data_smoke.py --keep-cache # leave dir for inspection
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from geom_herd.data.base import (
    AdapterMode, CacheMissError, FundingData, LiquidationData,
    OpenInterestData,
)
from geom_herd.data.cache import DiskCache
from geom_herd.data.coinglass import CoinglassAdapter


# ---------------------------------------------------------------------------
def _utc(s: str) -> datetime:
    """Parse 'YYYY-MM-DD' as UTC midnight."""
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _ts_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


# ---------------------------------------------------------------------------
# Synthetic fixtures in the shape Coinglass v4 actually returns
# ---------------------------------------------------------------------------
def fixture_funding(symbol: str, venue: str,
                    start: datetime, end: datetime,
                    interval_hours: int = 8):
    """Generate a plausible 'code=0, data=[…]' funding payload."""
    rows = []
    t = start
    i = 0
    while t < end:
        rows.append({
            "time":            _ts_ms(t),
            "fundingRate":     0.0001 + 0.00005 * ((-1) ** i),  # alternating
            "nextFundingTime": _ts_ms(t),
        })
        t = datetime.fromtimestamp(
            t.timestamp() + interval_hours * 3600, tz=timezone.utc
        )
        i += 1
    return {"code": "0", "msg": "ok", "data": rows}


def fixture_oi(symbol: str,
               start: datetime, end: datetime,
               interval_hours: int = 1):
    rows = []
    t = start
    base = 5.0e9
    i = 0
    while t < end:
        rows.append({
            "time":            _ts_ms(t),
            "openInterestUsd": base + i * 1.0e6,
            "openInterest":    (base + i * 1.0e6) / 50000.0,
        })
        t = datetime.fromtimestamp(
            t.timestamp() + interval_hours * 3600, tz=timezone.utc
        )
        i += 1
    return {"code": "0", "msg": "ok", "data": rows}


def fixture_liq(symbol: str,
                start: datetime, end: datetime,
                interval_hours: int = 1):
    rows = []
    t = start
    i = 0
    while t < end:
        # Occasional big cascade every 24 bars
        cascade = (i % 24 == 0 and i > 0)
        long_u = 5.0e6 * (20 if cascade else 1)
        short_u = 3.0e6 * (10 if cascade else 1)
        rows.append({
            "time":                _ts_ms(t),
            "longLiquidationUsd":  long_u,
            "shortLiquidationUsd": short_u,
        })
        t = datetime.fromtimestamp(
            t.timestamp() + interval_hours * 3600, tz=timezone.utc
        )
        i += 1
    return {"code": "0", "msg": "ok", "data": rows}


# ---------------------------------------------------------------------------
def seed_cache(cache: DiskCache) -> None:
    """Pre-populate the cache with fixtures the adapter will look for."""
    start = _utc("2026-03-01")
    end   = _utc("2026-03-08")

    # Funding: BTC on Binance, interval=8h
    cache.put(
        "coinglass", CoinglassAdapter.EP_FUNDING,
        {
            "symbol": "BTC", "exchange": "Binance", "interval": "8h",
            "start_ms": _ts_ms(start), "end_ms": _ts_ms(end),
        },
        fixture_funding("BTC", "Binance", start, end),
    )
    # OI: BTC aggregate, interval=1h
    cache.put(
        "coinglass", CoinglassAdapter.EP_OPEN_INTEREST,
        {
            "symbol": "BTC", "interval": "1h",
            "start_ms": _ts_ms(start), "end_ms": _ts_ms(end),
        },
        fixture_oi("BTC", start, end),
    )
    # Liquidations: BTC aggregate, interval=1h
    cache.put(
        "coinglass", CoinglassAdapter.EP_LIQUIDATION,
        {
            "symbol": "BTC", "interval": "1h",
            "start_ms": _ts_ms(start), "end_ms": _ts_ms(end),
        },
        fixture_liq("BTC", start, end),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="directory to use; default = fresh tmp dir")
    ap.add_argument("--keep-cache", action="store_true",
                    help="do not delete cache-dir on exit")
    args = ap.parse_args()

    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = Path(tempfile.mkdtemp(prefix="geomherd_smoke_"))
    else:
        cache_dir = cache_dir.expanduser().resolve()
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  Phase C foundation smoke — CoinglassAdapter + DiskCache")
    print("=" * 70)
    print(f"  cache dir = {cache_dir}")

    # ---- Step 1: seed cache, NO NETWORK ---------------------------------
    seed = DiskCache(root=cache_dir)
    seed_cache(seed)
    s = seed.stats()
    print(f"\nseeded cache: n_entries={s['n_entries']}  "
          f"bytes={s['bytes_on_disk']}  endpoints={s['endpoints']}")
    assert s["n_entries"] == 3, f"expected 3 fixtures, got {s['n_entries']}"

    # ---- Step 2: dry-run adapter, CACHE_ONLY ----------------------------
    dry_cache = DiskCache(root=cache_dir, freeze=True)
    cg = CoinglassAdapter(cache=dry_cache, mode=AdapterMode.CACHE_ONLY)
    print(f"\nadapter mode = {cg.mode.value}  (network disallowed)")

    start = _utc("2026-03-01")
    end   = _utc("2026-03-08")

    rows_f = cg.funding_rate_history(
        "BTC", venue="Binance", interval="8h", start=start, end=end,
    )
    assert len(rows_f) > 0 and isinstance(rows_f[0], FundingData), rows_f
    print(f"  funding: {len(rows_f)} rows  "
          f"first rate = {rows_f[0].funding_rate:+.5f}  "
          f"venue = {rows_f[0].venue}")

    rows_o = cg.open_interest_history(
        "BTC", interval="1h", start=start, end=end,
    )
    assert len(rows_o) > 0 and isinstance(rows_o[0], OpenInterestData), rows_o
    print(f"  OI     : {len(rows_o)} rows  "
          f"first OI = ${rows_o[0].oi_usd:,.0f}")

    rows_l = cg.liquidation_history(
        "BTC", interval="1h", start=start, end=end,
    )
    assert len(rows_l) > 0 and isinstance(rows_l[0], LiquidationData), rows_l
    cascades = [r for r in rows_l if r.total_liqs_usd > 1e8]
    print(f"  liqs   : {len(rows_l)} rows  "
          f"cascade bars (>$100M) = {len(cascades)}")

    stats = cg.stats()
    print(f"\nquota: {stats}")
    assert stats["network"] == 0, (
        f"adapter made {stats['network']} network calls in DRY_RUN — "
        f"this is a determinism violation"
    )
    assert stats["misses"] == 0, (
        f"adapter reported {stats['misses']} cache misses — "
        f"fixtures are incomplete"
    )
    print("  ✓ zero network calls (CACHE_ONLY honoured)")
    print("  ✓ zero cache misses (fixtures complete)")

    # ---- Step 3: replay determinism --------------------------------------
    rows_f2 = cg.funding_rate_history(
        "BTC", venue="Binance", interval="8h", start=start, end=end,
    )
    assert rows_f == rows_f2, "replay produced non-identical funding records"
    print("\n  ✓ replay determinism (funding records identical on re-call)")

    # ---- Step 4: missing key → CacheMissError ---------------------------
    # freeze=True: delete is a no-op on dry_cache; use mutable cache.
    mutable_cache = DiskCache(root=cache_dir, freeze=False)
    mutable_cache.delete(
        "coinglass", CoinglassAdapter.EP_FUNDING,
        {
            "symbol": "BTC", "exchange": "Binance", "interval": "8h",
            "start_ms": _ts_ms(start), "end_ms": _ts_ms(end),
        },
    )
    cg2 = CoinglassAdapter(cache=mutable_cache, mode=AdapterMode.CACHE_ONLY)
    try:
        cg2.funding_rate_history(
            "BTC", venue="Binance", interval="8h", start=start, end=end,
        )
    except CacheMissError as e:
        print("  ✓ cache miss in CACHE_ONLY raised CacheMissError as expected")
        print(f"    ({str(e)[:80]}...)")
    else:
        print("  ✗ expected CacheMissError but no exception was raised")
        return 2

    # ---- Step 5: different-params request must also miss ----------------
    try:
        cg2.funding_rate_history(
            "ETH", venue="Binance", interval="8h",
            start=start, end=end,    # different symbol, never cached
        )
    except CacheMissError:
        print("  ✓ never-cached symbol (ETH) raised CacheMissError")
    else:
        print("  ✗ expected CacheMissError on uncached symbol")
        return 2

    # ---- Step 6: manifest audit ----------------------------------------
    manifest_path = cache_dir / DiskCache.MANIFEST
    assert manifest_path.exists(), "manifest file was not created"
    with open(manifest_path, "r") as fh:
        manifest_lines = [line for line in fh if line.strip()]
    print(f"\n  manifest: {len(manifest_lines)} write entries")
    assert len(manifest_lines) >= 3, f"manifest too small: {len(manifest_lines)}"
    for line in manifest_lines:
        rec = json.loads(line)
        # manifest must never contain credentials
        blob = json.dumps(rec).lower()
        assert "api_key" not in blob, f"manifest leaks credential: {rec}"
        assert "cg-api-key" not in blob, f"manifest leaks header: {rec}"
        assert rec["adapter"] == "coinglass"
    print("  ✓ manifest contains no credential material")

    # ---- Summary -------------------------------------------------------
    print("\n" + "=" * 70)
    print("  PASS — Phase C data-layer foundation is dry-run clean")
    print("=" * 70)
    print("  G6 prerequisites validated:")
    print("    - CACHE_ONLY prevents network access")
    print("    - cache hits are deterministic across calls")
    print("    - cache misses surface as CacheMissError")
    print("    - audit manifest does not contain credentials")

    if not args.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"\n  cleaned up {cache_dir}")
    else:
        print(f"\n  kept cache at {cache_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())


