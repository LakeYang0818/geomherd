"""
geom_herd/trading/base.py
==========================

Typed records for the trading layer.  Shared between risk.py, broker.py
(TBD), paper.py (TBD), and live.py (TBD).

Everything here is intentionally passive — no methods that mutate state,
no I/O.  The records describe *what exists*; the actions that create
and change them live in the specific adapters.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Core enums
# ---------------------------------------------------------------------------
class Side(enum.Enum):
    BUY = "buy"
    SELL = "sell"

    @classmethod
    def parse(cls, v) -> "Side":
        if isinstance(v, cls):
            return v
        s = str(v).lower().strip()
        if s in ("buy", "long", "+"):
            return cls.BUY
        if s in ("sell", "short", "-"):
            return cls.SELL
        raise ValueError(f"unknown side {v!r}")


class PositionSide(enum.Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"

    @classmethod
    def parse(cls, v) -> "PositionSide":
        if isinstance(v, cls):
            return v
        s = str(v).lower().strip()
        if s in ("long", "+"):
            return cls.LONG
        if s in ("short", "-"):
            return cls.SHORT
        if s in ("flat", "0", ""):
            return cls.FLAT
        raise ValueError(f"unknown position side {v!r}")


# ---------------------------------------------------------------------------
# Order — a proposed trade, before it is checked or submitted
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Order:
    """A proposed order.  Immutable by design.

    `size_usd` is always positive and represents the absolute notional
    to trade.  Direction lives in `side`.

    `sector` and `venue` are optional but recommended — the risk gate's
    concentration rules bucket by them.  If None, the order aggregates
    into an `_unknown` bucket.
    """
    symbol: str
    side: Side
    size_usd: float
    venue: Optional[str] = None
    sector: Optional[str] = None
    client_id: Optional[str] = None           # caller-supplied idempotency id
    intent: Optional[str] = None              # "open" | "close" | "rebalance"
    meta: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.size_usd <= 0:
            raise ValueError(
                f"Order.size_usd must be positive (got {self.size_usd}); "
                f"direction goes in .side, not the sign of size_usd"
            )


# ---------------------------------------------------------------------------
# Position — what we currently hold
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Position:
    """A held position.  `size_usd` is signed: positive = long, negative
    = short, zero = flat.  `side` is derived and must agree with the
    sign — redundant but keeps code readable."""
    symbol: str
    size_usd: float
    side: PositionSide
    venue: Optional[str] = None
    sector: Optional[str] = None
    avg_price: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        # internal consistency
        if self.side is PositionSide.LONG and self.size_usd < 0:
            raise ValueError("long position has negative size_usd")
        if self.side is PositionSide.SHORT and self.size_usd > 0:
            raise ValueError("short position has positive size_usd")
        if self.side is PositionSide.FLAT and abs(self.size_usd) > 1e-9:
            raise ValueError("flat position has non-zero size_usd")

    @property
    def abs_size_usd(self) -> float:
        return abs(self.size_usd)


# ---------------------------------------------------------------------------
# AccountState — snapshot of the account at a moment in time
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AccountState:
    """Read-only snapshot of the trading account.

    `positions` is keyed by symbol.  `daily_pnl_usd` is the unrealized +
    realized P&L since the session boundary (operator defines when the
    'day' resets — usually 00:00 UTC for crypto, 09:30 ET for equities).
    `as_of` is the UTC timestamp this snapshot was taken.
    """
    nav_usd: float
    positions: Dict[str, Position]
    daily_pnl_usd: float
    as_of: datetime

    def __post_init__(self):
        if self.nav_usd <= 0:
            raise ValueError(
                f"AccountState.nav_usd must be positive; got {self.nav_usd}. "
                f"Seed with the opening equity before the first check."
            )
        if self.as_of.tzinfo is None:
            raise ValueError("AccountState.as_of must be tz-aware UTC")

    def gross_exposure_usd(self) -> float:
        return sum(p.abs_size_usd for p in self.positions.values())

    def exposure_by(self, key: str) -> Dict[str, float]:
        """Sum |size_usd| bucketed by `sector` or `venue`.

        Positions with the attribute == None go in the `_unknown` bucket.
        Raises for keys other than 'sector' or 'venue'.
        """
        if key not in ("sector", "venue"):
            raise ValueError(f"exposure_by: key must be 'sector' or 'venue', got {key!r}")
        buckets: Dict[str, float] = {}
        for p in self.positions.values():
            k = getattr(p, key) or "_unknown"
            buckets[k] = buckets.get(k, 0.0) + p.abs_size_usd
        return buckets


# ---------------------------------------------------------------------------
# MarketSnapshot — per-symbol market state the risk gate needs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketSnapshot:
    """Per-symbol snapshot used by rules that consult market state.

    `last_bar_ts` is the timestamp of the most recent market-data bar we
    received for this symbol.  The stale-feed rule fires on
    `now - last_bar_ts > max_feed_staleness_s`.

    `ews_history` is the tail of per-bar EWS scores produced by the
    online-EWS module (or the transformer's offline run, during paper).
    `ews_current` is a convenience for the last value; if None it's
    taken from `ews_history[-1]`.
    """
    symbol: str
    last_bar_ts: datetime
    ews_history: List[float] = field(default_factory=list)
    ews_current: Optional[float] = None

    def __post_init__(self):
        if self.last_bar_ts.tzinfo is None:
            raise ValueError("MarketSnapshot.last_bar_ts must be tz-aware UTC")

    @property
    def current_ews(self) -> Optional[float]:
        if self.ews_current is not None:
            return self.ews_current
        if self.ews_history:
            return self.ews_history[-1]
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


def flat_position(symbol: str) -> Position:
    return Position(symbol=symbol, size_usd=0.0, side=PositionSide.FLAT)


__all__ = [
    "Side", "PositionSide",
    "Order", "Position", "AccountState", "MarketSnapshot",
    "utc_now", "flat_position",
]


