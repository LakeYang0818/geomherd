"""
geom_herd.trading — order flow, risk gate, paper + live brokers.

Layout:
  base.py     — typed records (Order, Position, AccountState, MarketSnapshot)
  risk.py     — pre-trade risk gate with six invariants
  paper.py    — deterministic in-memory paper broker (C.1)
  broker.py   — abstract broker interface                  (TBD)
  live.py     — real broker adapter (operator-chosen)      (TBD)

See RUN.md §17 (risk gate) and §19 (paper broker).
"""
from geom_herd.trading.base import (
    AccountState, MarketSnapshot, Order, Position, PositionSide, Side,
    flat_position, utc_now,
)
from geom_herd.trading.paper import Fill, OrderResult, PaperBroker
from geom_herd.trading.risk import (
    RiskConfig, RiskDecision, RiskGate, Severity, Violation,
)

__all__ = [
    "Side", "PositionSide",
    "Order", "Position", "AccountState", "MarketSnapshot",
    "flat_position", "utc_now",
    "RiskGate", "RiskConfig", "RiskDecision", "Violation", "Severity",
    "PaperBroker", "Fill", "OrderResult",
]


