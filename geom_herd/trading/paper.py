"""
geom_herd/trading/paper.py
===========================

Deterministic in-memory paper broker.

Contract
--------
  1. **Every submit() goes through RiskGate.** No exception.  A hard
     rejection returns OrderResult.rejected — caller gets back the
     full RiskDecision for logging.  When R3 (daily loss) fires with
     `escalate_to_kill_switch=True`, the broker itself invokes
     `risk_gate.trigger_kill_switch()` — subsequent submits are then
     blocked by R6 until cleared.

  2. **Fills are deterministic.** Given the same sequence of
     `update_price` + `submit` calls, the final AccountState is
     byte-identical across runs.  No RNG, no wall-clock reads in R5
     (staleness uses `account.as_of` from the broker clock), no
     dict-iteration order dependencies.

  3. **Spot accounting works for both long and short** (short is
     modelled as negative units with proceeds booked to cash).  This
     keeps the arithmetic simple and symmetric.

Fill model
----------
Naive single-tick fill: `fill_price = last_price × (1 ± slippage_bps/1e4)`
where the sign is +slippage for BUY, -slippage for SELL.  Full fill,
no partials, no queue.  Fees are a flat `fee_bps × notional`.

This is deliberately unsophisticated.  Execution uncertainty tends to
mask strategy signal during Phase C validation, so we want a clean
execution floor while we're still debugging the model.  A real
depth-of-book fill simulator can drop in as a strategy on the
`FillModel` interface later; the rest of the broker is agnostic to
exactly how `_simulate_fill` produces a price.

Session mechanics
-----------------
`start_session(ts)` snapshots NAV so daily_pnl = current_NAV -
session_start_NAV.  Callers invoke this at 00:00 UTC (crypto) or
09:30 ET (equities) per their universe.  No automatic session
detection — explicit is better than clever here.

Persistence
-----------
`end_session(out_dir)` writes:
  out_dir/trade_log.csv     one row per fill
  out_dir/equity_curve.csv  one row per update_price() sample
  out_dir/summary.json      NAV, realized/unrealized, trade count
"""
from __future__ import annotations

import csv
import json
import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from geom_herd.trading.base import (
    AccountState, MarketSnapshot, Order, Position, PositionSide, Side,
    flat_position, utc_now,
)
from geom_herd.trading.risk import (
    RiskDecision, RiskGate,
)


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fill:
    """Record of a single executed order."""
    order_client_id: Optional[str]
    symbol: str
    side: Side
    requested_usd: float
    fill_price: float
    filled_units: float            # signed: positive = units added to position
    fees_usd: float
    realized_pnl_delta: float      # realized on this fill (zero on pure open)
    timestamp: datetime

    @property
    def notional_usd(self) -> float:
        return abs(self.filled_units) * self.fill_price


@dataclass(frozen=True)
class OrderResult:
    """Outcome of submit().  Exactly one of (fill, decision) is populated
    for risk rejects; operational rejects may have status=rejected_no_price."""
    order: Order
    status: str                     # "filled" | "rejected" | "rejected_no_price"
    fill: Optional[Fill] = None
    decision: Optional[RiskDecision] = None

    @classmethod
    def filled(cls, order: Order, fill: Fill) -> "OrderResult":
        return cls(order=order, status="filled", fill=fill)

    @classmethod
    def rejected(cls, order: Order, decision: RiskDecision) -> "OrderResult":
        return cls(order=order, status="rejected", decision=decision)


# ---------------------------------------------------------------------------
# PaperBroker
# ---------------------------------------------------------------------------
class PaperBroker:
    """In-memory paper-trading broker.

    Parameters
    ----------
    initial_cash_usd : float
        Opening equity.  Also used as the initial session-start NAV.
    risk_gate : RiskGate
        Pre-trade safety checks.  Every submit() is routed through.
    slippage_bps : float
        Bps applied to the last-price for each fill; +ve for BUY, -ve
        for SELL.  Default 5.
    fee_bps : float
        Fee charged on notional traded.  Default 10.
    ews_history_bars : int
        How many bars of EWS per symbol to keep for R4.  Default 16
        (≥ default `ews_lookback_bars=3` with a safety margin).
    start_ts : datetime
        Session-open timestamp.  Required; must be tz-aware UTC.
    """

    def __init__(
        self,
        initial_cash_usd: float,
        risk_gate: RiskGate,
        *,
        slippage_bps: float = 5.0,
        fee_bps: float = 10.0,
        ews_history_bars: int = 16,
        start_ts: Optional[datetime] = None,
    ):
        if initial_cash_usd <= 0:
            raise ValueError("initial_cash_usd must be positive")
        if start_ts is None:
            start_ts = utc_now()
        if start_ts.tzinfo is None:
            raise ValueError("start_ts must be tz-aware UTC")

        self.risk_gate = risk_gate
        self.slippage_bps = float(slippage_bps)
        self.fee_bps = float(fee_bps)
        self._ews_history_bars = int(ews_history_bars)

        self._cash_usd: float = float(initial_cash_usd)
        self._positions: Dict[str, Position] = {}
        self._last_price: Dict[str, float] = {}
        self._last_bar_ts: Dict[str, datetime] = {}
        self._ews_hist: Dict[str, Deque[float]] = {}

        # Session accounting
        self._session_start_ts: datetime = start_ts
        self._session_start_nav: float = float(initial_cash_usd)

        # Cumulative accounting
        self._realized_pnl_cum: float = 0.0
        self._fees_cum: float = 0.0
        self._trade_count: int = 0
        self._now: datetime = start_ts

        # Logs
        self._fills: List[Fill] = []
        self._results: List[OrderResult] = []
        self._equity_curve: List[Tuple[datetime, float, float, float, float]] = []

    # =================================================================
    # Market-data ingestion
    # =================================================================
    def update_price(
        self, symbol: str, price: float, timestamp: datetime,
    ) -> None:
        """Record the latest reference price for a symbol and advance
        the broker's notion of 'now'.  Also samples the equity curve."""
        if price <= 0:
            raise ValueError(f"price must be positive (got {price})")
        if timestamp.tzinfo is None:
            raise ValueError("timestamp must be tz-aware UTC")
        self._last_price[symbol] = float(price)
        self._last_bar_ts[symbol] = timestamp
        self._now = timestamp
        self._sample_equity()

    def update_ews(self, symbol: str, ews_value: float) -> None:
        """Push the most recent EWS score for a symbol into the rolling
        history the risk gate's R4 reads."""
        q = self._ews_hist.setdefault(
            symbol, deque(maxlen=self._ews_history_bars)
        )
        q.append(float(ews_value))

    # =================================================================
    # Session mechanics
    # =================================================================
    def start_session(self, timestamp: Optional[datetime] = None) -> None:
        """Mark a new session.  Resets daily_pnl by snapshotting NAV."""
        if timestamp is None:
            timestamp = self._now
        if timestamp.tzinfo is None:
            raise ValueError("timestamp must be tz-aware UTC")
        self._session_start_ts = timestamp
        self._session_start_nav = self.nav_usd()
        log.info("paper: session start at %s, nav=%.2f",
                 timestamp.isoformat(), self._session_start_nav)

    # =================================================================
    # Order submission
    # =================================================================
    def submit(self, order: Order) -> OrderResult:
        """Submit an order.  Runs it through the risk gate; on approval,
        simulates a fill and updates internal state."""
        if order.symbol not in self._last_price:
            result = OrderResult(
                order=order, status="rejected_no_price",
                decision=None, fill=None,
            )
            self._results.append(result)
            return result

        market = MarketSnapshot(
            symbol=order.symbol,
            last_bar_ts=self._last_bar_ts[order.symbol],
            ews_history=list(self._ews_hist.get(order.symbol, ())),
        )
        account = self.account_state()

        decision = self.risk_gate.check(order, account, market)
        if not decision.allowed:
            # R3 escalation — broker takes action on behalf of the caller.
            for v in decision.violations:
                if v.rule == "R3" and v.details.get("escalate_to_kill_switch"):
                    self.risk_gate.trigger_kill_switch(
                        reason=(
                            f"daily P&L ${account.daily_pnl_usd:,.0f} < "
                            f"cap ${-self.risk_gate.config.daily_loss_cap_pct_nav * account.nav_usd:,.0f}"
                        ),
                        triggered_by="paper_broker.R3_escalation",
                    )
            result = OrderResult.rejected(order, decision)
            self._results.append(result)
            log.info("paper: REJECTED %s — %s",
                     order.client_id, decision.summary())
            return result

        # Approved — simulate fill and apply to state
        fill = self._simulate_fill(order)
        self._apply_fill(order, fill)
        result = OrderResult.filled(order, fill)
        self._results.append(result)
        self._fills.append(fill)
        self._trade_count += 1
        log.info("paper: FILLED %s %s %.2f @ %.6f (rpnl=%.4f)",
                 order.side.value, order.symbol, order.size_usd,
                 fill.fill_price, fill.realized_pnl_delta)
        return result

    # =================================================================
    # Internal: fill simulation + position update
    # =================================================================
    def _simulate_fill(self, order: Order) -> Fill:
        last = self._last_price[order.symbol]
        slippage = self.slippage_bps / 1e4
        if order.side is Side.BUY:
            fill_price = last * (1.0 + slippage)
        else:
            fill_price = last * (1.0 - slippage)
        notional = order.size_usd
        fees = notional * (self.fee_bps / 1e4)
        units_unsigned = notional / fill_price
        filled_units = (
            +units_unsigned if order.side is Side.BUY else -units_unsigned
        )
        return Fill(
            order_client_id=order.client_id,
            symbol=order.symbol,
            side=order.side,
            requested_usd=notional,
            fill_price=fill_price,
            filled_units=filled_units,
            fees_usd=fees,
            realized_pnl_delta=0.0,           # placeholder; rewritten below
            timestamp=self._last_bar_ts[order.symbol],
        )

    def _apply_fill(self, order: Order, fill: Fill) -> None:
        """Mutate cash, position, realized_pnl from a fresh fill."""
        old_pos = self._positions.get(
            order.symbol, flat_position(order.symbol)
        )
        old_units = (
            old_pos.size_usd / old_pos.avg_price
            if old_pos.avg_price else 0.0
        )
        new_units_signed = old_units + fill.filled_units

        if order.side is Side.BUY:
            self._cash_usd -= fill.requested_usd + fill.fees_usd
        else:
            self._cash_usd += fill.requested_usd - fill.fees_usd
        self._fees_cum += fill.fees_usd

        realized = 0.0
        if old_units != 0.0 and (old_units * fill.filled_units) < 0:
            closed_units_abs = min(abs(old_units), abs(fill.filled_units))
            direction_sign = +1.0 if old_units > 0 else -1.0
            realized = (
                direction_sign
                * closed_units_abs
                * (fill.fill_price - (old_pos.avg_price or 0.0))
            )
            self._realized_pnl_cum += realized

        eps = 1e-9
        o = old_units
        i = fill.filled_units
        n = new_units_signed

        if abs(n) < eps:
            new_pos = flat_position(order.symbol)
        else:
            if o == 0.0:
                new_avg = fill.fill_price
            elif o * i > 0:
                new_avg = (
                    (o * (old_pos.avg_price or 0.0) + i * fill.fill_price) / n
                )
            elif o * n > 0:
                new_avg = old_pos.avg_price or fill.fill_price
            else:
                new_avg = fill.fill_price

            new_side = (PositionSide.LONG if n > 0
                        else PositionSide.SHORT)
            new_pos = Position(
                symbol=order.symbol,
                size_usd=n * new_avg,
                side=new_side,
                venue=order.venue, sector=order.sector,
                avg_price=new_avg,
            )

        if new_pos.side is PositionSide.FLAT:
            self._positions.pop(order.symbol, None)
        else:
            self._positions[order.symbol] = new_pos

        object.__setattr__(fill, "realized_pnl_delta", realized)

    # =================================================================
    # Queries
    # =================================================================
    def cash_usd(self) -> float:
        return self._cash_usd

    def positions(self) -> Dict[str, Position]:
        return dict(self._positions)

    def nav_usd(self) -> float:
        """NAV = cash + Σ(units × current_price)."""
        pos_value = 0.0
        for sym, pos in self._positions.items():
            if pos.side is PositionSide.FLAT or not pos.avg_price:
                continue
            units = pos.size_usd / pos.avg_price
            last = self._last_price.get(sym, pos.avg_price)
            pos_value += units * last
        return self._cash_usd + pos_value

    def daily_pnl_usd(self) -> float:
        return self.nav_usd() - self._session_start_nav

    def unrealized_pnl_usd(self) -> float:
        total = 0.0
        for sym, pos in self._positions.items():
            if pos.side is PositionSide.FLAT or not pos.avg_price:
                continue
            units = pos.size_usd / pos.avg_price
            last = self._last_price.get(sym, pos.avg_price)
            total += units * (last - pos.avg_price)
        return total

    def realized_pnl_usd(self) -> float:
        return self._realized_pnl_cum

    def fees_usd_cum(self) -> float:
        return self._fees_cum

    def trade_count(self) -> int:
        return self._trade_count

    def account_state(self) -> AccountState:
        nav = self.nav_usd()
        return AccountState(
            nav_usd=nav,
            positions=dict(self._positions),
            daily_pnl_usd=nav - self._session_start_nav,
            as_of=self._now,
        )

    # =================================================================
    # Logging / persistence
    # =================================================================
    def _sample_equity(self) -> None:
        self._equity_curve.append((
            self._now, self.nav_usd(), self._cash_usd,
            self._realized_pnl_cum, self.unrealized_pnl_usd(),
        ))

    def end_session(self, out_dir: Path) -> Dict[str, Path]:
        """Dump trade log, equity curve, and summary.  Returns the paths."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        trade_log_path = out_dir / "trade_log.csv"
        with open(trade_log_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([
                "timestamp", "symbol", "side", "requested_usd",
                "fill_price", "filled_units", "fees_usd",
                "realized_pnl_delta", "client_id",
            ])
            for f in self._fills:
                w.writerow([
                    f.timestamp.isoformat(), f.symbol, f.side.value,
                    f"{f.requested_usd:.6f}",
                    f"{f.fill_price:.10f}",
                    f"{f.filled_units:.10f}",
                    f"{f.fees_usd:.6f}",
                    f"{f.realized_pnl_delta:.6f}",
                    f.order_client_id or "",
                ])

        equity_path = out_dir / "equity_curve.csv"
        with open(equity_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([
                "timestamp", "nav_usd", "cash_usd",
                "realized_pnl_cum", "unrealized_pnl",
            ])
            for ts, nav, cash, rpl, upl in self._equity_curve:
                w.writerow([
                    ts.isoformat(),
                    f"{nav:.6f}", f"{cash:.6f}",
                    f"{rpl:.6f}", f"{upl:.6f}",
                ])

        summary_path = out_dir / "summary.json"
        summary = {
            "session_start_ts":      self._session_start_ts.isoformat(),
            "session_end_ts":        self._now.isoformat(),
            "session_start_nav":     self._session_start_nav,
            "session_end_nav":       self.nav_usd(),
            "daily_pnl_usd":         self.daily_pnl_usd(),
            "realized_pnl_cum_usd":  self._realized_pnl_cum,
            "unrealized_pnl_usd":    self.unrealized_pnl_usd(),
            "fees_cum_usd":          self._fees_cum,
            "trade_count":           self._trade_count,
            "n_positions":           len(self._positions),
            "rejections":            sum(
                1 for r in self._results if r.status != "filled"
            ),
            "symbols_traded":        sorted({f.symbol for f in self._fills}),
        }
        with open(summary_path, "w") as fh:
            json.dump(summary, fh, indent=2, default=str)

        return {
            "trade_log":     trade_log_path,
            "equity_curve":  equity_path,
            "summary":       summary_path,
        }


__all__ = ["PaperBroker", "Fill", "OrderResult"]


