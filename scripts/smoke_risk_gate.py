"""
experiments/run_risk_smoke.py
==============================

Risk-gate smoke: exercises every rule in isolation plus a few compound
cases.  Pure, no network, runs in <1s.

What this proves
----------------
  T1  Happy path: compliant order is allowed.
  T2  R1 position cap fires on oversized order.
  T3  R2 concentration cap fires when bucket exposure would breach.
  T4  R2 does NOT fire when the order reduces the bucket.
  T5  R3 daily loss cap fires on breach; decision.details flags
      escalate_to_kill_switch=True.
  T6  R4 curvature override blocks NEW opens when EWS > threshold for
      lookback_bars consecutive bars.
  T7  R4 ALLOWS a reducing trade during curvature override.
  T8  R4 does NOT fire when history is shorter than lookback_bars
      (cold-start).
  T9  R5 stale-feed rule blocks ALL trades (including reduces) when
      the feed is older than max_feed_staleness_s.
  T10 R6 kill-switch file blocks unconditionally; clear_kill_switch
      restores normal operation.
  T11 Multiple rules fire simultaneously — decision accumulates all.
  T12 trigger_kill_switch() writes a parseable JSON payload; the gate
      reads the reason back out correctly.

Running
-------
    python experiments/run_risk_smoke.py
    python experiments/run_risk_smoke.py --keep    # keep tmp kill-switch dir
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from geom_herd.trading.base import (
    AccountState, MarketSnapshot, Order, Position, PositionSide, Side,
    utc_now,
)
from geom_herd.trading.risk import (
    RiskConfig, RiskGate,
)


# ---------------------------------------------------------------------------
def _account(
    nav_usd: float = 1_000_000.0,
    positions=None,
    daily_pnl_usd: float = 0.0,
) -> AccountState:
    return AccountState(
        nav_usd=nav_usd,
        positions=dict(positions or {}),
        daily_pnl_usd=daily_pnl_usd,
        as_of=utc_now(),
    )


def _market(
    symbol: str = "BTC", last_bar_age_s: float = 5.0,
    ews_history=None,
) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol,
        last_bar_ts=utc_now() - timedelta(seconds=last_bar_age_s),
        ews_history=list(ews_history or []),
    )


def _order(
    symbol: str = "BTC", side: Side = Side.BUY,
    size_usd: float = 1000.0, sector: str = "crypto",
    venue: str = "Binance",
) -> Order:
    return Order(symbol=symbol, side=side, size_usd=size_usd,
                 sector=sector, venue=venue, client_id=f"test-{symbol}")


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    kill_dir = Path(tempfile.mkdtemp(prefix="geomherd_risk_"))
    kill_path = kill_dir / "KILL_SWITCH"
    cfg = RiskConfig(
        position_cap_pct_nav=0.005,      # 0.5% of NAV
        concentration_cap_pct_nav=0.05,  # 5%
        daily_loss_cap_pct_nav=0.01,     # 1%
        ews_threshold=0.70,
        ews_lookback_bars=3,
        max_feed_staleness_s=60.0,
        kill_switch_path=str(kill_path),
    )
    gate = RiskGate(config=cfg)

    print("=" * 70)
    print("  Risk-gate smoke — RiskGate with six invariants")
    print("=" * 70)
    print(f"  NAV = $1,000,000   cap_pct_nav = {cfg.position_cap_pct_nav*100}% "
          f"(= ${cfg.position_cap_pct_nav * 1e6:.0f})")
    print(f"  kill switch path = {kill_path}")

    failed: list[str] = []

    def expect(name: str, decision, *, allowed: bool, rules: tuple = ()):
        got_rules = decision.rules_fired
        ok = decision.allowed == allowed and all(r in got_rules for r in rules)
        tag = "✓" if ok else "✗"
        print(f"  {tag} {name:<50}  allowed={decision.allowed}  "
              f"rules={got_rules}")
        if not ok:
            failed.append(name)
            print(f"      summary: {decision.summary()}")

    # -------------------------------------------------------------------
    # T1: Happy path
    # -------------------------------------------------------------------
    d = gate.check(_order(size_usd=1000),
                   _account(),
                   _market(ews_history=[0.1, 0.2, 0.15]))
    expect("T1  happy path", d, allowed=True)

    # -------------------------------------------------------------------
    # T2: R1 position cap
    # -------------------------------------------------------------------
    d = gate.check(_order(size_usd=8000),     # 0.8% > 0.5% cap
                   _account(), _market(ews_history=[0.1, 0.1, 0.1]))
    expect("T2  R1 position cap over limit", d, allowed=False, rules=("R1",))

    # -------------------------------------------------------------------
    # T3: R2 concentration — exiting bucket already heavy
    # Pre-existing: $45k in sector=crypto on NAV=$1M → 4.5%.  Order
    # adds another $5k crypto → 5% exactly (still under), $10k → 5.5%
    # (breach).
    # -------------------------------------------------------------------
    big_pos = {
        "ETH": Position(symbol="ETH", size_usd=45_000,
                        side=PositionSide.LONG,
                        sector="crypto", venue="Coinbase"),
    }
    d = gate.check(_order(symbol="BTC", size_usd=4000,
                          sector="crypto"),    # post: 4.9% — OK
                   _account(positions=big_pos),
                   _market(ews_history=[0.1, 0.1, 0.1]))
    expect("T3a R2 concentration just under cap", d, allowed=True)

    d = gate.check(_order(symbol="BTC", size_usd=5000,        # R1 OK (0.5%)
                          sector="crypto"),                   # 50k post → 5% exact
                   _account(positions=big_pos),
                   _market(ews_history=[0.1, 0.1, 0.1]))
    # Exactly at cap — should still allow (rule is strict > not >=).
    expect("T3b R2 concentration at cap exactly", d, allowed=True)

    d = gate.check(_order(symbol="BTC", size_usd=5000,
                          sector="crypto"),
                   _account(nav_usd=999_000,                  # push cap below
                            positions=big_pos),
                   _market(ews_history=[0.1, 0.1, 0.1]))
    # New cap = 5% × 999k = 49,950.  Pre 45k + 5k = 50k > 49.95k → breach
    expect("T3c R2 concentration fires", d, allowed=False, rules=("R1", "R2"))

    # -------------------------------------------------------------------
    # T4: R2 allows a reducing order in a heavy bucket
    # -------------------------------------------------------------------
    # Reduce the existing ETH long by $3k.  Bucket exposure drops,
    # so R2 must not fire.
    d = gate.check(Order(symbol="ETH", side=Side.SELL, size_usd=3000,
                         sector="crypto", venue="Coinbase",
                         client_id="reduce-eth"),
                   _account(positions=big_pos),
                   _market(symbol="ETH", ews_history=[0.1, 0.1, 0.1]))
    expect("T4  R2 does not fire on reducing trade", d, allowed=True)

    # -------------------------------------------------------------------
    # T5: R3 daily loss cap
    # -------------------------------------------------------------------
    d = gate.check(_order(size_usd=1000),
                   _account(daily_pnl_usd=-11_000),  # -1.1% > 1% cap
                   _market(ews_history=[0.1, 0.1, 0.1]))
    expect("T5  R3 daily loss cap breach", d, allowed=False, rules=("R3",))
    # Verify the escalation flag.
    r3v = next(v for v in d.violations if v.rule == "R3")
    assert r3v.details.get("escalate_to_kill_switch") is True
    print(f"      details.escalate_to_kill_switch = "
          f"{r3v.details.get('escalate_to_kill_switch')}  ✓")

    # -------------------------------------------------------------------
    # T6: R4 curvature override blocks NEW exposure
    # -------------------------------------------------------------------
    d = gate.check(_order(size_usd=1000),
                   _account(),
                   _market(ews_history=[0.72, 0.85, 0.91]))
    expect("T6  R4 curvature blocks new open", d, allowed=False, rules=("R4",))

    # -------------------------------------------------------------------
    # T7: R4 ALLOWS reducing trade under curvature override
    #
    # Note R1's position cap applies to ORDER SIZE regardless of direction
    # — a big reducer still has execution risk.  For this test we use a
    # $4k reducer that fits inside the 0.5% ($5k) cap.  Operators who
    # need to close a large position should split into multiple orders,
    # which is what smart-order-routing in the broker layer does for
    # real deployments anyway.
    # -------------------------------------------------------------------
    pos = {"BTC": Position(symbol="BTC", size_usd=20_000,
                           side=PositionSide.LONG,
                           sector="crypto", venue="Binance")}
    d = gate.check(Order(symbol="BTC", side=Side.SELL, size_usd=4_000,
                         sector="crypto", venue="Binance",
                         client_id="reduce-btc"),
                   _account(positions=pos),
                   _market(ews_history=[0.72, 0.85, 0.91]))
    expect("T7  R4 allows reducing under curvature", d, allowed=True)

    # -------------------------------------------------------------------
    # T8: R4 cold-start — insufficient history
    # -------------------------------------------------------------------
    d = gate.check(_order(size_usd=1000),
                   _account(),
                   _market(ews_history=[0.95, 0.95]))     # only 2 bars
    expect("T8  R4 cold-start fails open", d, allowed=True)

    # -------------------------------------------------------------------
    # T9: R5 stale feed blocks everything
    # -------------------------------------------------------------------
    d = gate.check(_order(size_usd=1000),
                   _account(),
                   _market(last_bar_age_s=120.0,              # > 60s
                           ews_history=[0.1, 0.1, 0.1]))
    expect("T9a R5 stale feed blocks opens", d, allowed=False, rules=("R5",))

    # Reducing trade also blocked — R5 is stricter than R4.
    pos2 = {"BTC": Position(symbol="BTC", size_usd=20_000,
                            side=PositionSide.LONG,
                            sector="crypto", venue="Binance")}
    d = gate.check(Order(symbol="BTC", side=Side.SELL, size_usd=15_000,
                         sector="crypto", venue="Binance"),
                   _account(positions=pos2),
                   _market(last_bar_age_s=120.0,
                           ews_history=[0.1, 0.1, 0.1]))
    expect("T9b R5 stale feed blocks reduces too", d, allowed=False,
           rules=("R1", "R5"))

    # -------------------------------------------------------------------
    # T10: R6 kill switch
    # -------------------------------------------------------------------
    assert not gate.kill_switch_active()
    p = gate.trigger_kill_switch("unit-test triggered kill",
                                 triggered_by="test_t10")
    assert p == kill_path
    assert gate.kill_switch_active()
    d = gate.check(_order(size_usd=1000),
                   _account(),
                   _market(ews_history=[0.1, 0.1, 0.1]))
    expect("T10a R6 kill-switch blocks", d, allowed=False, rules=("R6",))

    # Info round-trip
    info = gate.kill_switch_info()
    assert info is not None
    assert info.get("reason") == "unit-test triggered kill"
    assert info.get("triggered_by") == "test_t10"
    print(f"  ✓ T10b R6 kill-switch payload round-trip: {info.get('reason')!r}")

    # Clear and retry
    cleared = gate.clear_kill_switch()
    assert cleared is True
    d = gate.check(_order(size_usd=1000),
                   _account(),
                   _market(ews_history=[0.1, 0.1, 0.1]))
    expect("T10c R6 cleared, trading resumes", d, allowed=True)

    # -------------------------------------------------------------------
    # T11: Multiple rules fire together — check accumulation
    # -------------------------------------------------------------------
    d = gate.check(_order(size_usd=10_000),          # R1 breach (1%)
                   _account(daily_pnl_usd=-20_000),  # R3 breach (-2%)
                   _market(last_bar_age_s=300,       # R5 stale
                           ews_history=[0.9, 0.9, 0.9]))  # R4 high
    # R4 also fires because the order OPENS new exposure.
    rules = set(d.rules_fired)
    print(f"  T11 compound failure: rules={sorted(rules)}")
    for required in ("R1", "R3", "R4", "R5"):
        assert required in rules, f"T11 missing {required}: {rules}"
    assert not d.allowed
    print("  ✓ T11 compound failure accumulated R1, R3, R4, R5")

    # -------------------------------------------------------------------
    # T12: live preset is stricter than paper preset
    # -------------------------------------------------------------------
    cfg_paper = RiskConfig.paper()
    cfg_live  = RiskConfig.live()
    assert cfg_live.position_cap_pct_nav < cfg_paper.position_cap_pct_nav
    assert cfg_live.daily_loss_cap_pct_nav < cfg_paper.daily_loss_cap_pct_nav
    assert cfg_live.max_feed_staleness_s < cfg_paper.max_feed_staleness_s
    assert cfg_live.ews_threshold < cfg_paper.ews_threshold
    print("  ✓ T12 live preset is tighter than paper preset on all axes")

    # -------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------
    print("\n" + "=" * 70)
    if failed:
        print("  FAIL — " + ", ".join(failed))
        print("=" * 70)
        if not args.keep:
            shutil.rmtree(kill_dir, ignore_errors=True)
        return 2
    print("  PASS — all 12 risk-gate scenarios verified")
    print("=" * 70)
    print("  Invariants validated:")
    print("    R1 position cap, R2 concentration (incl. reduces),")
    print("    R3 daily loss (with escalation flag),")
    print("    R4 curvature override (blocks opens, allows reduces, cold-start safe),")
    print("    R5 stale feed (blocks ALL including reduces),")
    print("    R6 kill-switch file (trigger, read-back, clear)")

    if not args.keep:
        shutil.rmtree(kill_dir, ignore_errors=True)
        print(f"\n  cleaned up {kill_dir}")
    else:
        print(f"\n  kept artifacts at {kill_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


