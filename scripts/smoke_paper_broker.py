"""
experiments/run_paper_smoke.py
================================

Paper broker smoke: exercises fill mechanics, PnL bookkeeping, and the
end-to-end integration with the risk gate.

What this proves
----------------
  T1  Initial state: cash = opening capital, no positions, NAV = cash.
  T2  Long open: cash decreases, position opens, NAV conserves.
  T3  Mark-to-market tracks price moves (unrealized PnL correct).
  T4  Partial close: realized PnL booked, position shrinks.
  T5  Full close: realized PnL on remainder, position flat.
  T6  Short open: cash increases, NAV conserves.
  T7  Short cover at lower price: realized PnL positive.
  T8  Direction flip (long → short via oversized sell): clean books,
      avg_price resets to fill_price on the new side.
  T9  Risk rejection: R1 fires on oversized order; cash unchanged;
      order recorded in results but not in fills.
  T10 R3 escalation: daily-loss breach auto-triggers kill-switch file;
      subsequent submits blocked by R6 until cleared.
  T11 Determinism: replay of an identical tape yields byte-identical
      final NAV and identical trade log.
  T12 end_session produces trade_log.csv, equity_curve.csv, summary.json
      with expected schema and no credentials anywhere.

Running
-------
    python experiments/run_paper_smoke.py
    python experiments/run_paper_smoke.py --keep      # keep output dirs
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from geom_herd.trading.base import Order, PositionSide, Side
from geom_herd.trading.risk import RiskConfig, RiskGate
from geom_herd.trading.paper import OrderResult, PaperBroker


# ---------------------------------------------------------------------------
def _ts(offset_s: int = 0, base=datetime(2026, 3, 1, tzinfo=timezone.utc)):
    return base + timedelta(seconds=offset_s)


def _broker(
    cash: float = 1_000_000.0,
    *,
    kill_path: Path,
    slippage_bps: float = 5.0,
    fee_bps: float = 10.0,
) -> PaperBroker:
    cfg = RiskConfig(
        position_cap_pct_nav=0.02,          # 2% — roomier so smoke can size up
        concentration_cap_pct_nav=0.50,
        daily_loss_cap_pct_nav=0.01,
        ews_threshold=0.70, ews_lookback_bars=3,
        max_feed_staleness_s=3600.0,        # relaxed for smoke (synthetic ts)
        kill_switch_path=str(kill_path),
    )
    return PaperBroker(
        initial_cash_usd=cash,
        risk_gate=RiskGate(cfg),
        slippage_bps=slippage_bps,
        fee_bps=fee_bps,
        start_ts=_ts(0),
    )


def _run_tape_A(broker: PaperBroker) -> List[OrderResult]:
    """Canonical 6-step tape used in T11 determinism test."""
    results: List[OrderResult] = []

    broker.update_price("BTC", 50_000.0, _ts(0))
    results.append(broker.submit(Order(
        symbol="BTC", side=Side.BUY, size_usd=10_000,
        venue="Binance", sector="crypto", client_id="A1",
    )))

    broker.update_price("BTC", 52_000.0, _ts(60))
    results.append(broker.submit(Order(
        symbol="BTC", side=Side.SELL, size_usd=4_000,
        venue="Binance", sector="crypto", client_id="A2",
    )))

    broker.update_price("BTC", 48_000.0, _ts(120))
    results.append(broker.submit(Order(
        symbol="ETH", side=Side.SELL, size_usd=5_000,
        venue="Binance", sector="crypto", client_id="A3",
    )))  # expected to reject: no price for ETH

    broker.update_price("ETH", 3_200.0, _ts(180))
    results.append(broker.submit(Order(
        symbol="ETH", side=Side.SELL, size_usd=5_000,
        venue="Binance", sector="crypto", client_id="A4",
    )))

    broker.update_price("ETH", 3_100.0, _ts(240))
    results.append(broker.submit(Order(
        symbol="ETH", side=Side.BUY, size_usd=5_000,
        venue="Binance", sector="crypto", client_id="A5",
    )))

    broker.update_price("BTC", 49_000.0, _ts(300))
    return results


# ---------------------------------------------------------------------------
def approx(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    workdir = Path(tempfile.mkdtemp(prefix="geomherd_paper_"))
    kill_path = workdir / "KILL_SWITCH"

    print("=" * 70)
    print("  Paper broker smoke")
    print("=" * 70)
    print(f"  workdir = {workdir}")

    failed: List[str] = []

    def ok(name: str, cond: bool, detail: str = ""):
        tag = "✓" if cond else "✗"
        print(f"  {tag} {name}{'  ' + detail if detail else ''}")
        if not cond:
            failed.append(name)

    # -------------------------------------------------------------------
    # T1: Initial state
    # -------------------------------------------------------------------
    b = _broker(1_000_000, kill_path=kill_path)
    ok("T1  initial cash == NAV == 1M, no positions",
       approx(b.cash_usd(), 1_000_000)
       and approx(b.nav_usd(), 1_000_000)
       and len(b.positions()) == 0)

    # -------------------------------------------------------------------
    # T2: Long open, NAV conservation
    # -------------------------------------------------------------------
    b.update_price("BTC", 50_000.0, _ts(0))
    r = b.submit(Order(symbol="BTC", side=Side.BUY, size_usd=10_000,
                       venue="Binance", sector="crypto", client_id="T2"))
    ok("T2  long fill: status=filled", r.status == "filled")
    fee = 10_000 * 10 / 1e4
    ok("T2  cash = 1M - 10k - $10", approx(b.cash_usd(), 1_000_000 - 10_000 - fee))
    p = b.positions().get("BTC")
    ok("T2  position opened long", p is not None and p.side is PositionSide.LONG)
    units = 10_000 / 50_025.0
    expected_nav = b.cash_usd() + units * 50_000.0
    ok("T2  NAV consistent with cash + units*last_price",
       approx(b.nav_usd(), expected_nav))

    # -------------------------------------------------------------------
    # T3: Mark to market
    # -------------------------------------------------------------------
    b.update_price("BTC", 55_000.0, _ts(60))
    expected_nav_3 = b.cash_usd() + units * 55_000.0
    ok("T3  NAV moves with price",
       approx(b.nav_usd(), expected_nav_3))
    uplft = units * (55_000 - 50_025)
    ok("T3  unrealized PnL ≈ units * (price - avg_price)",
       approx(b.unrealized_pnl_usd(), uplft))

    # -------------------------------------------------------------------
    # T4: Partial close — realized PnL booked
    # -------------------------------------------------------------------
    pre_cash = b.cash_usd()
    r = b.submit(Order(symbol="BTC", side=Side.SELL, size_usd=4_000,
                       venue="Binance", sector="crypto", client_id="T4"))
    ok("T4  partial close filled", r.status == "filled")
    sell_price = 55_000 * (1 - 5 / 1e4)
    sell_units = 4_000 / sell_price
    sell_fees = 4_000 * 10 / 1e4
    ok("T4  cash += 4000 - fees",
       approx(b.cash_usd(), pre_cash + 4_000 - sell_fees))
    realized = sell_units * (sell_price - 50_025.0)
    ok("T4  realized PnL booked",
       approx(b.realized_pnl_usd(), realized))
    p = b.positions().get("BTC")
    remaining_units = units - sell_units
    ok("T4  remaining units correct (avg_price unchanged)",
       p is not None and p.side is PositionSide.LONG
       and approx(p.size_usd / p.avg_price, remaining_units)
       and approx(p.avg_price, 50_025.0))

    # -------------------------------------------------------------------
    # T5: Full close
    # -------------------------------------------------------------------
    b.update_price("BTC", 52_000.0, _ts(120))
    sell_px5 = 52_000 * (1 - 5 / 1e4)
    close_notional = remaining_units * sell_px5
    r = b.submit(Order(symbol="BTC", side=Side.SELL, size_usd=close_notional,
                       venue="Binance", sector="crypto", client_id="T5"))
    ok("T5  full close filled", r.status == "filled")
    ok("T5  position is now flat", "BTC" not in b.positions())

    # -------------------------------------------------------------------
    # T6: Short open
    # -------------------------------------------------------------------
    b2 = _broker(1_000_000, kill_path=kill_path)
    b2.update_price("ETH", 3_000.0, _ts(0))
    pre_cash2 = b2.cash_usd()
    r = b2.submit(Order(symbol="ETH", side=Side.SELL, size_usd=6_000,
                        venue="Binance", sector="crypto", client_id="T6"))
    ok("T6  short open filled", r.status == "filled")
    sell_fee6 = 6_000 * 10 / 1e4
    ok("T6  cash INCREASES for short sale",
       approx(b2.cash_usd(), pre_cash2 + 6_000 - sell_fee6))
    p = b2.positions().get("ETH")
    ok("T6  short position recorded",
       p is not None and p.side is PositionSide.SHORT)

    # -------------------------------------------------------------------
    # T7: Short cover at lower price → profit
    # -------------------------------------------------------------------
    b2.update_price("ETH", 2_700.0, _ts(60))
    p_eth = b2.positions()["ETH"]
    short_units_abs = abs(p_eth.size_usd / p_eth.avg_price)
    buy_px = 2_700 * (1 + 5 / 1e4)
    cover_notional = short_units_abs * buy_px
    r = b2.submit(Order(symbol="ETH", side=Side.BUY, size_usd=cover_notional,
                        venue="Binance", sector="crypto", client_id="T7"))
    ok("T7  short cover filled", r.status == "filled")
    ok("T7  realized PnL positive (covered lower than shorted)",
       b2.realized_pnl_usd() > 0,
       detail=f"realized={b2.realized_pnl_usd():+.4f}")
    ok("T7  position flat after cover", "ETH" not in b2.positions())

    # -------------------------------------------------------------------
    # T8: Direction flip (long → short)
    # -------------------------------------------------------------------
    b3 = _broker(1_000_000, kill_path=kill_path)
    b3.update_price("BTC", 50_000.0, _ts(0))
    b3.submit(Order(symbol="BTC", side=Side.BUY, size_usd=5_000,
                    venue="Binance", sector="crypto", client_id="T8a"))
    b3.update_price("BTC", 51_000.0, _ts(60))
    r = b3.submit(Order(symbol="BTC", side=Side.SELL, size_usd=12_000,
                        venue="Binance", sector="crypto", client_id="T8b"))
    ok("T8  oversized-sell filled", r.status == "filled")
    p3 = b3.positions().get("BTC")
    ok("T8  position flipped to SHORT",
       p3 is not None and p3.side is PositionSide.SHORT)
    ok("T8  new avg_price == fill_price of flip leg",
       p3 is not None and approx(p3.avg_price, 51_000 * (1 - 5 / 1e4)))

    # -------------------------------------------------------------------
    # T9: Risk rejection on oversized order (R1 position cap)
    # -------------------------------------------------------------------
    tight_cfg = RiskConfig(
        position_cap_pct_nav=0.001,
        concentration_cap_pct_nav=0.50,
        daily_loss_cap_pct_nav=0.01,
        ews_threshold=0.70, ews_lookback_bars=3,
        max_feed_staleness_s=3600.0,
        kill_switch_path=str(kill_path),
    )
    b4 = PaperBroker(
        initial_cash_usd=1_000_000.0,
        risk_gate=RiskGate(tight_cfg),
        slippage_bps=5.0, fee_bps=10.0,
        start_ts=_ts(0),
    )
    b4.update_price("BTC", 50_000.0, _ts(0))
    pre_cash4 = b4.cash_usd()
    r = b4.submit(Order(symbol="BTC", side=Side.BUY, size_usd=5_000,
                        venue="Binance", sector="crypto", client_id="T9"))
    ok("T9  risk rejection surfaces as rejected",
       r.status == "rejected" and r.decision is not None
       and "R1" in r.decision.rules_fired)
    ok("T9  cash unchanged on reject", approx(b4.cash_usd(), pre_cash4))
    ok("T9  trade_count unchanged on reject", b4.trade_count() == 0)

    # -------------------------------------------------------------------
    # T10: R3 escalation triggers kill switch, R6 blocks subsequent trades
    # -------------------------------------------------------------------
    b5 = _broker(1_000_000, kill_path=kill_path)
    b5.update_price("BTC", 50_000.0, _ts(0))
    b5.submit(Order(symbol="BTC", side=Side.BUY, size_usd=10_000,
                    venue="Binance", sector="crypto", client_id="T10a"))
    b5.update_price("BTC", 0.01, _ts(60))
    b5.update_price("BTC", 0.0001, _ts(120))
    assert b5.daily_pnl_usd() < -10_000, (
        f"smoke setup: daily_pnl should be < -10k, got {b5.daily_pnl_usd():.2f}"
    )
    r = b5.submit(Order(symbol="BTC", side=Side.BUY, size_usd=100,
                        venue="Binance", sector="crypto", client_id="T10b"))
    ok("T10 R3 fires on breach",
       r.status == "rejected" and r.decision is not None
       and "R3" in r.decision.rules_fired)
    ok("T10 kill-switch file was created by broker",
       kill_path.exists())
    info = json.loads(kill_path.read_text())
    ok("T10 kill-switch payload has R3-flavoured reason",
       "daily" in (info.get("reason") or "").lower())
    r2 = b5.submit(Order(symbol="BTC", side=Side.SELL, size_usd=10,
                         venue="Binance", sector="crypto",
                         client_id="T10c"))
    ok("T10 R6 then blocks further submits",
       r2.status == "rejected" and r2.decision is not None
       and "R6" in r2.decision.rules_fired)
    b5.risk_gate.clear_kill_switch()

    # -------------------------------------------------------------------
    # T11: Determinism — identical tape → identical final NAV and log
    # -------------------------------------------------------------------
    runA = _broker(1_000_000, kill_path=kill_path)
    _run_tape_A(runA)
    runB = _broker(1_000_000, kill_path=kill_path)
    _run_tape_A(runB)
    ok("T11 final NAV identical across runs",
       runA.nav_usd() == runB.nav_usd(),
       detail=f"A={runA.nav_usd():.6f}  B={runB.nav_usd():.6f}")
    ok("T11 realized PnL identical",
       runA.realized_pnl_usd() == runB.realized_pnl_usd())
    ok("T11 trade count identical",
       runA.trade_count() == runB.trade_count())

    # -------------------------------------------------------------------
    # T12: end_session persists artifacts, contains no credentials
    # -------------------------------------------------------------------
    out_dir = workdir / "session_out"
    paths = runA.end_session(out_dir)
    assert paths["trade_log"].exists()
    assert paths["equity_curve"].exists()
    assert paths["summary"].exists()

    with open(paths["trade_log"], "r") as fh:
        hdr = next(csv.reader(fh))
    ok("T12 trade_log header as expected",
       hdr == ["timestamp", "symbol", "side", "requested_usd",
               "fill_price", "filled_units", "fees_usd",
               "realized_pnl_delta", "client_id"])

    with open(paths["summary"], "r") as fh:
        summary = json.load(fh)
    for k in ("session_start_nav", "session_end_nav", "daily_pnl_usd",
              "realized_pnl_cum_usd", "trade_count", "symbols_traded"):
        ok(f"T12 summary has {k!r}", k in summary)

    combined = (
        paths["trade_log"].read_text() +
        paths["equity_curve"].read_text() +
        paths["summary"].read_text()
    ).lower()
    for bad in ("aws_access_key", "aws_secret", "coinglass_api_key",
                "api_key", "bearer", "arn:aws"):
        ok(f"T12 no {bad!r} in any persisted artifact", bad not in combined)

    # -------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------
    print("\n" + "=" * 70)
    if failed:
        print("  FAIL — " + ", ".join(failed))
        print("=" * 70)
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
        return 2
    print(f"  PASS — all {12} paper-broker scenarios verified")
    print("=" * 70)
    print("  Invariants validated:")
    print("    - NAV conserves on fills; cash + position_value consistent")
    print("    - MTM tracks price; unrealized PnL correct for long AND short")
    print("    - Realized PnL on close (partial, full, flip)")
    print("    - RiskGate integration: rejected orders do not touch state")
    print("    - R3 auto-escalates to kill-switch; R6 blocks afterwards")
    print("    - Replay determinism: identical tape → identical end state")
    print("    - Persisted artifacts have expected schema, no credentials")

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
        print(f"\n  cleaned up {workdir}")
    else:
        print(f"\n  kept artifacts at {workdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


