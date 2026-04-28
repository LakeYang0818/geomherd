"""
geom_herd/trading/risk.py
==========================

Pre-trade risk gate — nothing submits an order without clearing this.

The gate is a pure function: it takes a proposed Order, the current
AccountState, the relevant MarketSnapshot, and returns a RiskDecision
that is either ALLOW or REJECT (with every rule that fired attached,
not just the first one).  No I/O except for reading the kill-switch
file on disk.

The six invariants
------------------
  R1  Position cap             — |order| ≤ position_cap_pct_nav × NAV
                                 (checks the ORDER size, not post-trade)
  R2  Concentration cap        — post-trade bucket exposure
                                 ≤ concentration_cap_pct_nav × NAV,
                                 bucketed by sector AND venue
  R3  Daily loss cap           — daily_pnl_usd / NAV ≥ -daily_loss_cap
                                 (breach BLOCKS and flags for kill-switch)
  R4  Curvature override       — if EWS > threshold for lookback_bars
                                 consecutive bars, block NEW exposure
                                 (but still allow reducing trades)
  R5  Stale-feed refuse        — (now - last_bar_ts) ≤ max_feed_staleness_s
                                 (blocks ALL trades, including reduces)
  R6  Kill-switch file         — if $GEOMHERD_KILL_SWITCH file exists,
                                 block ALL trades until operator deletes it

Why "block all including reduces" for R5 but not R4?
  — R5 is an informational failure: we don't know the current price so
    even a close-out is dangerous (wrong exit price, stop-loss
    miscalibrated).  Fail safe = don't trade.
  — R4 is a regime warning: markets are probably in a cascade.  Closing
    EXISTING risk is fine and often exactly what you want.  We only
    stop opening new.

Design principles
-----------------
  * Rules accumulate — one Decision can carry multiple fired rules.
  * Each rule returns (fired, severity, message).  severity is
    "hard" (always blocks) or "soft" (informational only).
  * The gate never writes the kill-switch file; it only reads it.
    Trigger logic (e.g. "daily loss breached → halt for the session")
    normally lives in the caller; `PaperBroker` (§19) auto-invokes
    `trigger_kill_switch` on R3 as the reference C.1 implementation.

Config
------
RiskConfig is a frozen dataclass.  Presets:
  * RiskConfig.paper()  — relaxed defaults for small-notional paper runs
  * RiskConfig.live()   — tighter defaults for small-live deployment

The caller can also load from YAML (risk/default.yaml, risk/live.yaml)
via RiskConfig.from_yaml(), gated on a PyYAML import.

Usage
-----
    from geom_herd.trading.risk import RiskGate, RiskConfig
    from geom_herd.trading.base import Order, Side

    gate = RiskGate(config=RiskConfig.paper())
    decision = gate.check(order, account, market)
    if not decision.allowed:
        log.warning("risk rejected %s: %s", order.client_id, decision.summary())
        return
    broker.submit(order)
"""
from __future__ import annotations

import enum
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from geom_herd.trading.base import (
    AccountState, MarketSnapshot, Order, Position, PositionSide, Side,
    utc_now,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskConfig:
    """Risk-gate configuration.  All `*_pct_nav` are expressed as
    fractions (0.005 = 0.5%), not percentages (0.5)."""
    # R1
    position_cap_pct_nav: float = 0.005
    # R2
    concentration_cap_pct_nav: float = 0.05
    concentration_buckets: Tuple[str, ...] = ("sector", "venue")
    # R3
    daily_loss_cap_pct_nav: float = 0.01
    # R4
    ews_threshold: float = 0.70
    ews_lookback_bars: int = 3
    # R5
    max_feed_staleness_s: float = 60.0
    # R6
    kill_switch_path: str = "results/KILL_SWITCH"

    @classmethod
    def paper(cls) -> "RiskConfig":
        return cls(
            position_cap_pct_nav=0.005,      # 0.5%
            concentration_cap_pct_nav=0.05,  # 5%
            daily_loss_cap_pct_nav=0.01,     # 1%
            ews_threshold=0.70,
            ews_lookback_bars=3,
            max_feed_staleness_s=60.0,
            kill_switch_path=os.environ.get(
                "GEOMHERD_KILL_SWITCH", "results/KILL_SWITCH",
            ),
        )

    @classmethod
    def live(cls) -> "RiskConfig":
        return cls(
            position_cap_pct_nav=0.0025,     # 0.25%  — tighter
            concentration_cap_pct_nav=0.03,  # 3%
            daily_loss_cap_pct_nav=0.005,    # 0.5%
            ews_threshold=0.60,              # more sensitive
            ews_lookback_bars=2,             # react faster
            max_feed_staleness_s=30.0,       # tighter staleness
            kill_switch_path=os.environ.get(
                "GEOMHERD_KILL_SWITCH", "results/KILL_SWITCH",
            ),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "RiskConfig":
        """Load from YAML.  Requires PyYAML.  All fields optional; missing
        ones fall back to paper() defaults."""
        try:
            import yaml  # type: ignore
        except ImportError as e:
            raise ImportError(
                "RiskConfig.from_yaml requires PyYAML (`pip install pyyaml`)"
            ) from e
        with open(path, "r") as fh:
            d = yaml.safe_load(fh) or {}
        base = cls.paper()
        return cls(
            position_cap_pct_nav=float(d.get(
                "position_cap_pct_nav", base.position_cap_pct_nav)),
            concentration_cap_pct_nav=float(d.get(
                "concentration_cap_pct_nav", base.concentration_cap_pct_nav)),
            concentration_buckets=tuple(d.get(
                "concentration_buckets", base.concentration_buckets)),
            daily_loss_cap_pct_nav=float(d.get(
                "daily_loss_cap_pct_nav", base.daily_loss_cap_pct_nav)),
            ews_threshold=float(d.get("ews_threshold", base.ews_threshold)),
            ews_lookback_bars=int(d.get("ews_lookback_bars", base.ews_lookback_bars)),
            max_feed_staleness_s=float(d.get(
                "max_feed_staleness_s", base.max_feed_staleness_s)),
            kill_switch_path=str(d.get(
                "kill_switch_path", base.kill_switch_path)),
        )


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------
class Severity(enum.Enum):
    HARD = "hard"       # always blocks
    SOFT = "soft"       # informational; does not block on its own


@dataclass(frozen=True)
class Violation:
    rule: str           # "R1" | "R2" | ... | "R6"
    severity: Severity
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    violations: Tuple[Violation, ...] = ()
    checked_at: datetime = field(default_factory=utc_now)

    @property
    def hard_violations(self) -> Tuple[Violation, ...]:
        return tuple(v for v in self.violations if v.severity is Severity.HARD)

    @property
    def rules_fired(self) -> Tuple[str, ...]:
        return tuple(v.rule for v in self.violations)

    def summary(self) -> str:
        if not self.violations:
            return "ALLOW"
        parts = [f"{v.rule}[{v.severity.value}] {v.message}"
                 for v in self.violations]
        tag = "BLOCK" if not self.allowed else "WARN"
        return f"{tag}: " + "; ".join(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_reducing(order: Order, position: Optional[Position]) -> bool:
    """Does this order REDUCE the current position, rather than open/add?

    Long + sell → reducing
    Short + buy → reducing
    Else (flat, same-direction add, opposite-direction flip) → not reducing.
    A flip (long $5M, sell $8M → net short $3M) is treated as NOT
    reducing, because it increases risk rather than closing.
    """
    if position is None or position.side is PositionSide.FLAT:
        return False
    if position.side is PositionSide.LONG and order.side is Side.SELL:
        return order.size_usd <= position.abs_size_usd + 1e-9
    if position.side is PositionSide.SHORT and order.side is Side.BUY:
        return order.size_usd <= position.abs_size_usd + 1e-9
    return False


def _post_trade_bucket(
    order: Order, account: AccountState, key: str
) -> Tuple[str, float]:
    """Compute the post-trade gross exposure in the bucket this order
    belongs to.  `key` is 'sector' or 'venue'.

    Returns (bucket_label, new_abs_exposure_usd).
    """
    bucket_key = getattr(order, key) or "_unknown"
    current = account.exposure_by(key).get(bucket_key, 0.0)

    # How much does THIS order change the bucket exposure?
    pos = account.positions.get(order.symbol)
    delta = order.size_usd
    if pos is not None and pos.side is not PositionSide.FLAT:
        # If order reduces, bucket exposure goes DOWN by min(|order|, |pos|)
        # and any residual flips direction (adds full |residual|).
        if _is_reducing(order, pos):
            delta = -order.size_usd
        else:
            # Same-direction add, or direction flip.  Flip case: closes
            # |pos|, then opens |order - pos| in opposite direction.
            # Net bucket impact: |order - pos| - |pos| = order - 2|pos|
            # if order > |pos|.  We conservatively take delta = +order
            # here (worst case) — the concentration rule wants to catch
            # the over-leverage, and this errs on the side of blocking.
            # If this is too strict in practice we can refine.
            pass

    new_exposure = max(0.0, current + delta)
    return bucket_key, new_exposure


# ---------------------------------------------------------------------------
# Rule functions.  Each takes (order, account, market, config) and
# returns an Optional[Violation] — None if the rule did not fire.
# ---------------------------------------------------------------------------
def _rule_R1_position_cap(
    order: Order, account: AccountState, market: MarketSnapshot,
    cfg: RiskConfig,
) -> Optional[Violation]:
    limit = cfg.position_cap_pct_nav * account.nav_usd
    if order.size_usd > limit + 1e-9:
        return Violation(
            rule="R1", severity=Severity.HARD,
            message=(
                f"order notional ${order.size_usd:,.0f} exceeds position cap "
                f"${limit:,.0f} ({cfg.position_cap_pct_nav*100:.2f}% of "
                f"NAV ${account.nav_usd:,.0f})"
            ),
            details={
                "order_usd": order.size_usd, "limit_usd": limit,
                "nav_usd": account.nav_usd,
                "cap_pct_nav": cfg.position_cap_pct_nav,
            },
        )
    return None


def _rule_R2_concentration(
    order: Order, account: AccountState, market: MarketSnapshot,
    cfg: RiskConfig,
) -> Optional[Violation]:
    limit = cfg.concentration_cap_pct_nav * account.nav_usd
    fired = []
    details: Dict[str, Any] = {"limit_usd": limit,
                               "cap_pct_nav": cfg.concentration_cap_pct_nav}
    for bucket_key in cfg.concentration_buckets:
        label, new_exp = _post_trade_bucket(order, account, bucket_key)
        details[bucket_key] = {"label": label, "post_trade_usd": new_exp}
        if new_exp > limit + 1e-9:
            fired.append(f"{bucket_key}={label} post-trade "
                         f"${new_exp:,.0f} > ${limit:,.0f}")
    if fired:
        return Violation(
            rule="R2", severity=Severity.HARD,
            message="concentration cap breached: " + "; ".join(fired),
            details=details,
        )
    return None


def _rule_R3_daily_loss(
    order: Order, account: AccountState, market: MarketSnapshot,
    cfg: RiskConfig,
) -> Optional[Violation]:
    cap_usd = -cfg.daily_loss_cap_pct_nav * account.nav_usd  # negative
    if account.daily_pnl_usd < cap_usd - 1e-9:
        return Violation(
            rule="R3", severity=Severity.HARD,
            message=(
                f"daily P&L ${account.daily_pnl_usd:,.0f} below cap "
                f"${cap_usd:,.0f} ({-cfg.daily_loss_cap_pct_nav*100:.2f}% "
                f"of NAV ${account.nav_usd:,.0f}); "
                f"caller SHOULD trigger kill-switch"
            ),
            details={
                "daily_pnl_usd": account.daily_pnl_usd,
                "cap_usd": cap_usd,
                "nav_usd": account.nav_usd,
                "cap_pct_nav": cfg.daily_loss_cap_pct_nav,
                "escalate_to_kill_switch": True,
            },
        )
    return None


def _rule_R4_curvature(
    order: Order, account: AccountState, market: MarketSnapshot,
    cfg: RiskConfig,
) -> Optional[Violation]:
    # Only applies when the order INCREASES exposure.  Reducing is fine.
    pos = account.positions.get(order.symbol)
    if _is_reducing(order, pos):
        return None

    hist = market.ews_history
    if len(hist) < cfg.ews_lookback_bars:
        # Not enough history to fire — fail open (don't block).  This is
        # the desired behaviour on cold start.
        return None
    tail = hist[-cfg.ews_lookback_bars:]
    if all(v > cfg.ews_threshold for v in tail):
        return Violation(
            rule="R4", severity=Severity.HARD,
            message=(
                f"curvature override active: EWS > {cfg.ews_threshold:.2f} "
                f"for last {cfg.ews_lookback_bars} bars "
                f"(tail={['%.3f' % v for v in tail]}); "
                f"only reducing trades are allowed"
            ),
            details={
                "ews_threshold": cfg.ews_threshold,
                "lookback_bars": cfg.ews_lookback_bars,
                "tail": list(tail),
            },
        )
    return None


def _rule_R5_stale_feed(
    order: Order, account: AccountState, market: MarketSnapshot,
    cfg: RiskConfig,
) -> Optional[Violation]:
    # Use account.as_of as "now" rather than wall-clock utc_now().  This
    # matters for determinism: on replay, the broker's internal clock
    # (fed by update_price) advances with the tape, and R5 must compute
    # staleness against THAT clock, not the replay wall-clock — otherwise
    # the same tape produces different staleness checks in different
    # processes.
    age_s = (account.as_of - market.last_bar_ts).total_seconds()
    if age_s > cfg.max_feed_staleness_s:
        return Violation(
            rule="R5", severity=Severity.HARD,
            message=(
                f"feed stale: last bar for {market.symbol} is "
                f"{age_s:.1f}s old (cap {cfg.max_feed_staleness_s:.1f}s); "
                f"blocking ALL trades on this symbol"
            ),
            details={
                "symbol": market.symbol,
                "age_s": age_s,
                "max_staleness_s": cfg.max_feed_staleness_s,
                "last_bar_ts": market.last_bar_ts.isoformat(),
                "as_of": account.as_of.isoformat(),
            },
        )
    return None


def _rule_R6_kill_switch(
    order: Order, account: AccountState, market: MarketSnapshot,
    cfg: RiskConfig,
) -> Optional[Violation]:
    p = Path(cfg.kill_switch_path)
    if p.exists():
        reason = "<no reason file>"
        try:
            content = p.read_text().strip()
            if content:
                try:
                    reason = json.loads(content).get("reason", content)
                except json.JSONDecodeError:
                    reason = content[:200]
        except OSError:
            pass
        return Violation(
            rule="R6", severity=Severity.HARD,
            message=f"kill-switch file present at {p}: {reason}",
            details={"kill_switch_path": str(p), "reason": reason},
        )
    return None


_RULES = [
    _rule_R1_position_cap,
    _rule_R2_concentration,
    _rule_R3_daily_loss,
    _rule_R4_curvature,
    _rule_R5_stale_feed,
    _rule_R6_kill_switch,
]


# ---------------------------------------------------------------------------
# RiskGate
# ---------------------------------------------------------------------------
class RiskGate:
    """Stateless risk gate.

    Reconstruct one per process; check() is safe to call concurrently
    so long as the AccountState / MarketSnapshot you pass are snapshots.
    """

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig.paper()

    # -----------------------------------------------------------------
    def check(
        self, order: Order, account: AccountState, market: MarketSnapshot,
    ) -> RiskDecision:
        """Run all rules.  Returns allowed=True iff no HARD violation
        fired.  All fired rules, hard or soft, are attached to the
        decision for diagnostics."""
        violations: List[Violation] = []
        for rule in _RULES:
            v = rule(order, account, market, self.config)
            if v is not None:
                violations.append(v)
        allowed = not any(v.severity is Severity.HARD for v in violations)
        return RiskDecision(
            allowed=allowed,
            violations=tuple(violations),
        )

    # -----------------------------------------------------------------
    # Kill-switch management — intentionally separate from check().
    # The gate observes state; callers decide when to escalate.
    # -----------------------------------------------------------------
    def trigger_kill_switch(
        self, reason: str, *, triggered_by: str = "risk_gate",
    ) -> Path:
        """Create the kill-switch file.  Idempotent — overwriting with a
        new reason is fine.  Returns the path."""
        p = Path(self.config.kill_switch_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "triggered_at": utc_now().isoformat(),
            "triggered_by": triggered_by,
            "reason":       reason,
        }
        p.write_text(json.dumps(payload, indent=2))
        return p

    def clear_kill_switch(self) -> bool:
        """Remove the kill-switch file.  Returns True if deleted, False
        if it was not present."""
        p = Path(self.config.kill_switch_path)
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return False

    def kill_switch_active(self) -> bool:
        return Path(self.config.kill_switch_path).exists()

    def kill_switch_info(self) -> Optional[Dict[str, Any]]:
        p = Path(self.config.kill_switch_path)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return {"reason": "<unparseable>"}


__all__ = [
    "RiskConfig", "RiskGate", "RiskDecision", "Violation", "Severity",
]


