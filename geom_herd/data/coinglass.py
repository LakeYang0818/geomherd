"""
geom_herd/data/coinglass.py
============================

Coinglass adapter — funding rates, aggregate open interest, and
aggregate liquidations.  First concrete implementation of the Phase C
data layer because crypto offers the strongest and cleanest herding
signal: 24/7 markets, no circuit breakers, high retail participation,
liquidation cascades publicly observable.

This adapter intentionally covers three endpoints only — the ones
GeomHerd's real-data ladder needs:

    funding_rate_history   — perp funding rate ~ noise-trader sentiment
    open_interest_history  — aggregate OI ~ leverage stock (fragility)
    liquidation_history    — aggregate liqs ~ cascade ground truth

Not covered: long/short ratio, taker volumes, options flow.  These can
be added as separate methods later without schema migration because
the record types each have a `raw` pass-through field.

Contract
--------
  • Every method honours `AdapterMode` via `_cached_call()`.
  • In DRY_RUN / CACHE_ONLY, a cache miss raises CacheMissError — NEVER
    falls back to the network.  This is the determinism guarantee gate
    G6 relies on.
  • Credentials are read from `COINGLASS_API_KEY` at request time and
    never written to the cache, manifest, or audit log.
  • Base URL is configurable via `COINGLASS_BASE_URL` env var; default is
    the v4 public endpoint.  Bump this if Coinglass changes API version.
  • Respects `$GEOMHERD_CACHE_DIR` through the shared DiskCache.

Error model
-----------
  • 401 / 403          → AuthError
  • 429 / quota reject → RateLimitError
  • 5xx                → UpstreamError (after retries)
  • Malformed body     → SchemaError
  • Network down + CACHE_ONLY → CacheMissError

Retries
-------
Exponential backoff up to `--max-retries` (default 5) on 429 and 5xx,
with a jittered sleep 1s, 2s, 4s, 8s, 16s.  Not applied in DRY_RUN.
"""

from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional
from urllib import error as urllib_error, parse as urllib_parse, request as urllib_request

from geom_herd.data.base import (
    AdapterMode, AuthError, BaseAdapter, CacheMissError, FundingData,
    LiquidationData, OpenInterestData, RateLimitError, SchemaError,
    UpstreamError, require_utc,
)
from geom_herd.data.cache import DiskCache


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_DEFAULT_BASE_URL = "https://open-api-v4.coinglass.com/api"
_DEFAULT_TIMEOUT_S = 30.0
_DEFAULT_MAX_RETRIES = 5


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
class CoinglassAdapter(BaseAdapter):
    """Coinglass futures-market adapter.

    Usage
    -----
        from geom_herd.data.cache import DiskCache
        from geom_herd.data.coinglass import CoinglassAdapter
        from geom_herd.data.base import AdapterMode

        cache = DiskCache()
        cg = CoinglassAdapter(cache=cache, mode=AdapterMode.CACHE_FIRST)
        rows = cg.funding_rate_history("BTC", venue="Binance",
                                       interval="8h",
                                       start=utc_now(),
                                       end=utc_now())
    """

    name = "coinglass"

    # Endpoint path fragments.  Override by subclassing if Coinglass
    # reshuffles paths in a future version.
    EP_FUNDING = "/futures/fundingRate/history"
    EP_OPEN_INTEREST = "/futures/openInterest/history"
    EP_LIQUIDATION = "/futures/liquidation/history"

    def __init__(
        self,
        *,
        cache: Optional[DiskCache] = None,
        mode: Optional[AdapterMode] = None,
        base_url: Optional[str] = None,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        audit_log_path: Optional[str] = None,
        api_key_env: str = "COINGLASS_API_KEY",
    ):
        super().__init__(mode=mode, cache=cache, audit_log_path=audit_log_path)
        self.base_url = (
            base_url
            or os.environ.get("COINGLASS_BASE_URL")
            or _DEFAULT_BASE_URL
        ).rstrip("/")
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self._api_key_env = api_key_env

    # ----- public endpoint methods -------------------------------------
    def funding_rate_history(
        self,
        symbol: str,
        *,
        venue: str,
        interval: str = "8h",
        start: datetime,
        end: datetime,
    ) -> List[FundingData]:
        start = require_utc(start, "start")
        end = require_utc(end, "end")
        if end <= start:
            raise ValueError(f"end ({end}) must be after start ({start})")
        params = {
            "symbol":   symbol.upper(),
            "exchange": venue,
            "interval": interval,
            "start_ms": int(start.timestamp() * 1000),
            "end_ms":   int(end.timestamp() * 1000),
        }
        payload = self._cached_call(self.EP_FUNDING, params)
        return [self._parse_funding(item, symbol, venue)
                for item in self._unwrap_list(payload, self.EP_FUNDING)]

    def open_interest_history(
        self,
        symbol: str,
        *,
        interval: str = "1h",
        start: datetime,
        end: datetime,
        venue: Optional[str] = None,
    ) -> List[OpenInterestData]:
        start = require_utc(start, "start")
        end = require_utc(end, "end")
        if end <= start:
            raise ValueError(f"end ({end}) must be after start ({start})")
        params: Dict[str, Any] = {
            "symbol":   symbol.upper(),
            "interval": interval,
            "start_ms": int(start.timestamp() * 1000),
            "end_ms":   int(end.timestamp() * 1000),
        }
        if venue is not None:
            params["exchange"] = venue
        payload = self._cached_call(self.EP_OPEN_INTEREST, params)
        return [self._parse_oi(item, symbol, venue)
                for item in self._unwrap_list(payload, self.EP_OPEN_INTEREST)]

    def liquidation_history(
        self,
        symbol: str,
        *,
        interval: str = "1h",
        start: datetime,
        end: datetime,
        venue: Optional[str] = None,
    ) -> List[LiquidationData]:
        start = require_utc(start, "start")
        end = require_utc(end, "end")
        if end <= start:
            raise ValueError(f"end ({end}) must be after start ({start})")
        params: Dict[str, Any] = {
            "symbol":   symbol.upper(),
            "interval": interval,
            "start_ms": int(start.timestamp() * 1000),
            "end_ms":   int(end.timestamp() * 1000),
        }
        if venue is not None:
            params["exchange"] = venue
        payload = self._cached_call(self.EP_LIQUIDATION, params)
        return [self._parse_liquidation(item, symbol, venue)
                for item in self._unwrap_list(payload, self.EP_LIQUIDATION)]

    # ----- caching / networking ---------------------------------------
    def _cached_call(
        self,
        endpoint: str,
        params: Mapping[str, Any],
    ) -> Any:
        """Mode-aware fetch with logging and retries."""
        # 1) Cache lookup first for all non-LIVE modes
        if self.cache is not None and self.mode is not AdapterMode.LIVE:
            entry = self.cache.get(self.name, endpoint, params)
            if entry is not None:
                self._bump("hits")
                self._audit("cache_hit", endpoint=endpoint, params=dict(params))
                return entry.value

        # 2) Cache-only: refuse network
        if not self.mode.allows_network:
            self._bump("misses")
            self._audit("cache_miss_refuse_network",
                        endpoint=endpoint, params=dict(params))
            raise CacheMissError(
                f"coinglass cache miss on {endpoint} in mode={self.mode.value}; "
                f"not allowed to hit network. "
                f"Prewarm the cache with mode=LIVE or CACHE_FIRST."
            )

        # 3) Network path (LIVE or CACHE_FIRST-with-miss)
        self._bump("misses")
        self._bump("network")
        self._audit("network_fetch", endpoint=endpoint, params=dict(params))
        payload = self._http_get_with_retries(endpoint, params)

        # 4) Write-through
        if self.cache is not None and self.mode.allows_cache_writes:
            self.cache.put(self.name, endpoint, params, payload)

        return payload

    def _http_get_with_retries(
        self,
        endpoint: str,
        params: Mapping[str, Any],
    ) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._http_get(endpoint, params)
            except (RateLimitError, UpstreamError) as e:
                last_err = e
                if attempt == self.max_retries:
                    break
                sleep_s = (2 ** attempt) + random.uniform(0, 0.5)
                self._audit("retry", endpoint=endpoint,
                            attempt=attempt, sleep_s=sleep_s,
                            error=type(e).__name__)
                time.sleep(sleep_s)
        self._bump("errors")
        assert last_err is not None
        raise last_err

    def _http_get(
        self,
        endpoint: str,
        params: Mapping[str, Any],
    ) -> Any:
        api_key = os.environ.get(self._api_key_env, "").strip()
        if not api_key:
            raise AuthError(
                f"environment variable {self._api_key_env} is empty or unset"
            )

        query = urllib_parse.urlencode(params)
        url = f"{self.base_url}{endpoint}?{query}"

        req = urllib_request.Request(
            url,
            headers={
                "accept":        "application/json",
                "CG-API-KEY":    api_key,          # Coinglass v4 header name
                "user-agent":    "geomherd/0.1",
            },
            method="GET",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
                status = resp.status
                body = resp.read()
        except urllib_error.HTTPError as e:
            body = e.read() if e.fp is not None else b""
            status = e.code
            if status in (401, 403):
                raise AuthError(
                    f"coinglass auth failed ({status}) on {endpoint}"
                ) from None
            if status == 429:
                raise RateLimitError(
                    f"coinglass rate-limited ({status}) on {endpoint}"
                ) from None
            if 500 <= status < 600:
                raise UpstreamError(
                    f"coinglass 5xx ({status}) on {endpoint}"
                ) from None
            raise UpstreamError(
                f"coinglass unexpected {status} on {endpoint}: "
                f"{body[:200]!r}"
            ) from None
        except urllib_error.URLError as e:
            raise UpstreamError(f"coinglass URL error on {endpoint}: {e}") from None

        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SchemaError(
                f"coinglass returned non-JSON body on {endpoint}: {e}"
            ) from None

    # ----- schema validation ------------------------------------------
    @staticmethod
    def _unwrap_list(payload: Any, endpoint: str) -> List[Mapping[str, Any]]:
        """Coinglass wraps list responses in `{"code":"0","data":[...]}`.

        We accept either the wrapper or a raw list, and reject anything
        else so upstream schema changes fail loudly."""
        if isinstance(payload, list):
            return payload
        if not isinstance(payload, dict):
            raise SchemaError(
                f"expected dict or list from {endpoint}, got {type(payload).__name__}"
            )
        # v4 uses "code" string, older versions used int.
        code = payload.get("code")
        if code is not None and str(code) not in ("0", "200"):
            msg = payload.get("msg") or payload.get("message") or "<no msg>"
            raise UpstreamError(
                f"coinglass error on {endpoint}: code={code} msg={msg}"
            )
        data = payload.get("data")
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "list" in data and isinstance(data["list"], list):
            # some endpoints nest as data.list
            return data["list"]
        raise SchemaError(
            f"{endpoint}: response had no `data` list; keys={list(payload)!r}"
        )

    @staticmethod
    def _parse_funding(
        item: Mapping[str, Any], symbol: str, venue: str
    ) -> FundingData:
        try:
            ts_ms = int(item.get("time") or item.get("ts") or item["timestamp"])
        except (KeyError, TypeError, ValueError) as e:
            raise SchemaError(f"funding row missing timestamp: {item!r}") from e
        try:
            rate = float(item.get("fundingRate")
                         if "fundingRate" in item else item["rate"])
        except (KeyError, TypeError, ValueError) as e:
            raise SchemaError(f"funding row missing rate: {item!r}") from e
        nft_raw = item.get("nextFundingTime") or item.get("next_funding_time")
        nft = (datetime.fromtimestamp(int(nft_raw) / 1000, tz=timezone.utc)
               if nft_raw is not None else None)
        return FundingData(
            symbol=symbol.upper(),
            timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
            funding_rate=rate,
            venue=venue,
            next_funding_time=nft,
            raw=dict(item),
        )

    @staticmethod
    def _parse_oi(
        item: Mapping[str, Any], symbol: str, venue: Optional[str]
    ) -> OpenInterestData:
        try:
            ts_ms = int(item.get("time") or item.get("ts") or item["timestamp"])
        except (KeyError, TypeError, ValueError) as e:
            raise SchemaError(f"OI row missing timestamp: {item!r}") from e
        try:
            oi_usd = float(
                item.get("openInterestUsd")
                or item.get("open_interest_usd")
                or item["usd"]
            )
        except (KeyError, TypeError, ValueError) as e:
            raise SchemaError(f"OI row missing oi_usd: {item!r}") from e
        contracts = item.get("openInterest") or item.get("open_interest")
        return OpenInterestData(
            symbol=symbol.upper(),
            timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
            oi_usd=oi_usd,
            oi_contracts=(float(contracts) if contracts is not None else None),
            venue=venue,
            raw=dict(item),
        )

    @staticmethod
    def _parse_liquidation(
        item: Mapping[str, Any], symbol: str, venue: Optional[str]
    ) -> LiquidationData:
        try:
            ts_ms = int(item.get("time") or item.get("ts") or item["timestamp"])
        except (KeyError, TypeError, ValueError) as e:
            raise SchemaError(f"liq row missing timestamp: {item!r}") from e
        # Coinglass historically names these longLiquidationUsd /
        # shortLiquidationUsd, but older payloads use liquidationLongUsd.
        def _get(*keys: str) -> float:
            for k in keys:
                if k in item and item[k] is not None:
                    return float(item[k])
            raise SchemaError(f"liq row missing any of {keys}: {item!r}")
        long_u  = _get("longLiquidationUsd", "liquidationLongUsd", "longUsd")
        short_u = _get("shortLiquidationUsd", "liquidationShortUsd", "shortUsd")
        return LiquidationData(
            symbol=symbol.upper(),
            timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
            long_liqs_usd=long_u,
            short_liqs_usd=short_u,
            venue=venue,
            raw=dict(item),
        )


__all__ = ["CoinglassAdapter"]


