"""
geom_herd/data/base.py
=======================

Foundations for the Phase C data layer: typed data records, the
AdapterMode enum, the DataAdapter Protocol, and the exception hierarchy
every concrete adapter is expected to raise.

Design principles
-----------------

1. **Dry-run determinism.** Every adapter must honour `AdapterMode`:

     LIVE         — always hit the network
     CACHE_FIRST  — try disk cache, fall back to network on miss  (C.1+)
     CACHE_ONLY   — refuse to hit the network; miss is a hard error (C.0)
     DRY_RUN      — alias for CACHE_ONLY + the cache is frozen (no writes)

   Once you have run a C.0 batch once in LIVE mode to populate the cache,
   all subsequent DRY_RUN runs must produce byte-identical outputs.  This
   is gate G6.

2. **Cache keys never contain credentials.**  Cache key = sha256 of
   (adapter_name, endpoint, canonical_params).  API keys are read from
   environment variables at call time and dropped as soon as the request
   is signed.  Never write them to disk.

3. **Schemas are narrow.**  We only store the fields GeomHerd actually
   uses.  A broker-specific bar or funding record with 40 exotic fields
   is decomposed into the minimal typed record below.  Anything extra
   goes into a `raw` passthrough dict (so audit reconstruction is
   still possible) but is not treated as structured data.

4. **Every timestamp is UTC.**  All adapter contracts take and return
   `datetime` with tzinfo = timezone.utc.  Naive datetimes are a bug.

Downstream
----------
  • geom_herd.data.cache.DiskCache     — content-addressable JSON cache
  • geom_herd.data.coinglass.*         — first concrete adapter
  • (next)  yahoo.py, benzinga.py, nansen.py, massive.py
"""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import (
    Any, Dict, List, Mapping, Optional, Protocol,
    runtime_checkable,
)


# ---------------------------------------------------------------------------
# Mode enum — how aggressively an adapter is allowed to touch the network
# ---------------------------------------------------------------------------
class AdapterMode(enum.Enum):
    LIVE        = "live"
    CACHE_FIRST = "cache_first"
    CACHE_ONLY  = "cache_only"
    DRY_RUN     = "dry_run"

    @property
    def allows_network(self) -> bool:
        return self in (AdapterMode.LIVE, AdapterMode.CACHE_FIRST)

    @property
    def allows_cache_writes(self) -> bool:
        return self in (AdapterMode.LIVE, AdapterMode.CACHE_FIRST)

    @classmethod
    def from_env(cls, default: "AdapterMode" = None) -> "AdapterMode":
        """Resolve mode from GEOMHERD_ENV={dry_run,paper,live}.

        GEOMHERD_ENV=dry_run   → DRY_RUN
        GEOMHERD_ENV=paper     → CACHE_FIRST
        GEOMHERD_ENV=live      → LIVE
        unset                  → `default` (or CACHE_FIRST)
        """
        raw = os.environ.get("GEOMHERD_ENV", "").lower().strip()
        if raw == "dry_run":
            return cls.DRY_RUN
        if raw == "paper":
            return cls.CACHE_FIRST
        if raw == "live":
            return cls.LIVE
        return default or cls.CACHE_FIRST


# ---------------------------------------------------------------------------
# Exception hierarchy — concrete adapters SHOULD raise these, not stdlib ones
# ---------------------------------------------------------------------------
class DataAdapterError(Exception):
    """Base class for all adapter-level failures."""


class CacheMissError(DataAdapterError):
    """Raised in CACHE_ONLY / DRY_RUN when the disk cache has no entry."""


class RateLimitError(DataAdapterError):
    """HTTP 429 or equivalent quota breach."""


class UpstreamError(DataAdapterError):
    """5xx or a well-formed error payload from the upstream service."""


class AuthError(DataAdapterError):
    """Missing or rejected credentials (401 / 403)."""


class SchemaError(DataAdapterError):
    """Response did not match the adapter's expected schema."""


class StaleFeedError(DataAdapterError):
    """Most-recent bar is older than the configured max-staleness window.

    Raised in paper/live mode only.  The risk gate consumes this as an
    immediate kill signal: no orders may be submitted against a stale feed.
    """


# ---------------------------------------------------------------------------
# Typed data records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BarData:
    """OHLCV bar.  Used by yahoo, massive, coinglass."""
    symbol: str
    timestamp: datetime        # UTC, start-of-bar
    open: float
    high: float
    low: float
    close: float
    volume: float
    interval: str              # "1m", "5m", "1h", "1d", etc.
    venue: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class FundingData:
    """Perp funding-rate observation.  Used by coinglass."""
    symbol: str
    timestamp: datetime
    funding_rate: float        # as a fraction (0.0001 = 0.01% = 1 bp)
    venue: str
    next_funding_time: Optional[datetime] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class OpenInterestData:
    """Aggregate open interest.  Used by coinglass."""
    symbol: str
    timestamp: datetime
    oi_usd: float              # notional in USD
    oi_contracts: Optional[float] = None
    venue: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class LiquidationData:
    """Aggregate liquidations in a time window.  Used by coinglass.

    This is the closest real-data analogue of the ABM's cascade events.
    In Phase C the cascade labels for EWS evaluation will be derived
    from liquidations_usd > threshold, not from token tails.
    """
    symbol: str
    timestamp: datetime
    long_liqs_usd: float
    short_liqs_usd: float
    venue: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def total_liqs_usd(self) -> float:
        return self.long_liqs_usd + self.short_liqs_usd


@dataclass(frozen=True)
class NewsItem:
    """A single news / ratings / earnings item.  Used by benzinga, yahoo news."""
    id: str                    # deterministic id from the upstream source
    timestamp: datetime        # publication time, UTC
    headline: str
    body: Optional[str]
    symbols: List[str]
    source: str                # "benzinga", "yahoo_news", ...
    url: Optional[str] = None
    sentiment: Optional[float] = None         # filled by narrative LLM
    uncertainty: Optional[float] = None       # filled by narrative LLM
    narrative_strength: Optional[float] = None
    half_life_hours: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class WalletFlow:
    """Wallet-level net flow in a time window.  Used by nansen.

    The O(n)-vector ABM treats wallet flows as observations of the
    external field σ_i.  A sudden synchronisation of large wallet flows
    is a direct analogue of magnetisation |m| rising in the model.
    """
    wallet: str                # address or clustered label
    symbol: str
    timestamp: datetime
    net_flow_usd: float        # positive = inflow to wallet
    direction: str             # "inflow" | "outflow" | "net"
    venue: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


def require_utc(dt: datetime, field_name: str = "timestamp") -> datetime:
    """Assert a datetime is tz-aware and UTC.  Converts if tz-aware non-UTC."""
    if dt.tzinfo is None:
        raise ValueError(
            f"{field_name} is naive; adapter API requires tz-aware UTC datetimes"
        )
    if dt.tzinfo.utcoffset(dt).total_seconds() != 0:
        return dt.astimezone(timezone.utc)
    return dt


def record_to_dict(rec: Any) -> Dict[str, Any]:
    """Serialize a dataclass record to a JSON-safe dict.  datetime → ISO8601."""
    d = asdict(rec)
    for k, v in list(d.items()):
        if isinstance(v, datetime):
            d[k] = v.isoformat()
    return d


def dict_to_bar(d: Mapping[str, Any]) -> BarData:
    return BarData(
        symbol=d["symbol"],
        timestamp=datetime.fromisoformat(d["timestamp"]),
        open=float(d["open"]), high=float(d["high"]),
        low=float(d["low"]),  close=float(d["close"]),
        volume=float(d["volume"]),
        interval=d["interval"],
        venue=d.get("venue"),
        raw=dict(d.get("raw") or {}),
    )


def dict_to_funding(d: Mapping[str, Any]) -> FundingData:
    return FundingData(
        symbol=d["symbol"],
        timestamp=datetime.fromisoformat(d["timestamp"]),
        funding_rate=float(d["funding_rate"]),
        venue=d["venue"],
        next_funding_time=(
            datetime.fromisoformat(d["next_funding_time"])
            if d.get("next_funding_time") else None
        ),
        raw=dict(d.get("raw") or {}),
    )


def dict_to_oi(d: Mapping[str, Any]) -> OpenInterestData:
    return OpenInterestData(
        symbol=d["symbol"],
        timestamp=datetime.fromisoformat(d["timestamp"]),
        oi_usd=float(d["oi_usd"]),
        oi_contracts=(float(d["oi_contracts"])
                      if d.get("oi_contracts") is not None else None),
        venue=d.get("venue"),
        raw=dict(d.get("raw") or {}),
    )


def dict_to_liquidation(d: Mapping[str, Any]) -> LiquidationData:
    return LiquidationData(
        symbol=d["symbol"],
        timestamp=datetime.fromisoformat(d["timestamp"]),
        long_liqs_usd=float(d["long_liqs_usd"]),
        short_liqs_usd=float(d["short_liqs_usd"]),
        venue=d.get("venue"),
        raw=dict(d.get("raw") or {}),
    )


# ---------------------------------------------------------------------------
# Protocol every concrete adapter must satisfy
# ---------------------------------------------------------------------------
@runtime_checkable
class DataAdapter(Protocol):
    """Minimal shape every data source exposes."""

    #: Short stable identifier used in cache keys.  MUST NOT change between
    #: releases — changing it invalidates all on-disk caches.
    name: str

    #: Resolved mode the adapter is operating in.
    mode: AdapterMode

    def health(self) -> Dict[str, Any]:
        """Return a small dict describing connectivity status.  Pure; may
        consult the cache but must not perform a real API call."""
        ...


# ---------------------------------------------------------------------------
# Base implementation the concrete adapters inherit from
# ---------------------------------------------------------------------------
class BaseAdapter:
    """Shared plumbing: mode resolution, audit logging, quota counter.

    Subclasses must set `self.name` and implement the endpoint methods.
    They call `self._cached_call(endpoint, params, fetcher, max_age_s, parser)`
    rather than reaching for the network directly.
    """

    name: str = "base"

    def __init__(
        self,
        mode: Optional[AdapterMode] = None,
        cache: Optional["DiskCache"] = None,   # noqa: F821 forward ref
        audit_log_path: Optional[str] = None,
    ):
        self.mode = mode or AdapterMode.from_env()
        self.cache = cache                      # may be None in unit tests
        self._quota = {"hits": 0, "misses": 0, "network": 0, "errors": 0}
        self._audit_log_path = audit_log_path

    # --- quota / audit -------------------------------------------------
    def stats(self) -> Dict[str, int]:
        return dict(self._quota)

    def _bump(self, key: str) -> None:
        self._quota[key] = self._quota.get(key, 0) + 1

    def _audit(self, event: str, **fields: Any) -> None:
        """Append a JSON line to the audit log.  Never includes credentials."""
        if not self._audit_log_path:
            return
        import json
        rec = {
            "ts": utc_now().isoformat(),
            "adapter": self.name,
            "mode": self.mode.value,
            "event": event,
            **fields,
        }
        try:
            with open(self._audit_log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            # Audit logging must never block the request.
            pass

    # --- health default ------------------------------------------------
    def health(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "cache_configured": self.cache is not None,
            **self.stats(),
        }


__all__ = [
    "AdapterMode",
    "DataAdapter", "BaseAdapter",
    "DataAdapterError", "CacheMissError", "RateLimitError",
    "UpstreamError", "AuthError", "SchemaError", "StaleFeedError",
    "BarData", "FundingData", "OpenInterestData", "LiquidationData",
    "NewsItem", "WalletFlow",
    "utc_now", "require_utc", "record_to_dict",
    "dict_to_bar", "dict_to_funding", "dict_to_oi", "dict_to_liquidation",
]


