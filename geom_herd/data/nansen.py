"""
geom_herd/data/nansen.py
========================

Optional Nansen REST helper for wallet-label flow aggregates. Endpoints and
payload shapes change upstream — confirm against current Nansen API docs
before production use.

Auth: ``NANSEN_API_KEY`` (header ``apiKey``). Base URL overridable via
``NANSEN_BASE_URL`` (default ``https://api.nansen.ai``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib import error as urllib_error, parse as urllib_parse, request as urllib_request

_DEFAULT_BASE = "https://api.nansen.ai"
_DEFAULT_TIMEOUT_S = 30.0


@dataclass
class NansenClient:
    """Minimal client: ``agent_fraction`` from labeled flow volumes per window."""

    api_key: str
    base_url: str = _DEFAULT_BASE

    AGENT_LABELS = frozenset(
        {
            "MEV Bot",
            "Arbitrage Bot",
            "Sandwich Bot",
            "Smart Money",
            "Market Maker",
            "High Frequency Trader",
            "CEX Market Maker",
            "Algorithmic Trader",
        }
    )

    def __post_init__(self) -> None:
        self.base_url = (os.environ.get("NANSEN_BASE_URL") or self.base_url).rstrip("/")

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        q = urllib_parse.urlencode(params or {})
        url = f"{self.base_url}{path}"
        if q:
            url = f"{url}?{q}"
        req = urllib_request.Request(
            url,
            headers={"apiKey": self.api_key, "accept": "application/json"},
            method="GET",
        )
        try:
            with urllib_request.urlopen(req, timeout=_DEFAULT_TIMEOUT_S) as resp:
                body = resp.read()
        except urllib_error.HTTPError as e:
            body = e.read() if e.fp is not None else b""
            raise RuntimeError(f"nansen HTTP {e.code}: {body[:300]!r}") from None
        except urllib_error.URLError as e:
            raise RuntimeError(f"nansen URL error: {e}") from None
        try:
            out = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise RuntimeError(f"nansen non-JSON: {e}") from None
        if not isinstance(out, dict):
            raise RuntimeError(f"nansen expected dict, got {type(out).__name__}")
        return out

    def agent_fraction(
        self,
        token_address: str,
        chain: str,
        t0: datetime,
        t1: datetime,
    ) -> float:
        """Share of USD volume from ``AGENT_LABELS`` in ``[t0, t1]``, or NaN."""
        try:
            payload = self._get(
                f"/api/v1/tokens/{chain}/{token_address}/flows",
                {
                    "from": t0.isoformat(),
                    "to": t1.isoformat(),
                    "granularity": "hour",
                },
            )
        except Exception as e:  # noqa: BLE001
            print(f"[nansen] warn: {e}")
            return float("nan")

        total = 0.0
        agent = 0.0
        for w in payload.get("windows", []):
            flows = w.get("flows_by_label", {})
            for label, usd in flows.items():
                total += float(usd)
                if label in self.AGENT_LABELS:
                    agent += float(usd)
        if total <= 0.0:
            return float("nan")
        return agent / total

    def agent_fraction_series(
        self,
        chain: str,
        address: str,
        t0: datetime,
        t1: datetime,
    ) -> Dict[int, float]:
        """Map Unix second at hour start -> agent-labeled volume share in ``[0, 1]``."""
        try:
            payload = self._get(
                f"/api/v1/tokens/{chain}/{address}/flows",
                {
                    "from": t0.isoformat(),
                    "to": t1.isoformat(),
                    "granularity": "hour",
                },
            )
        except Exception as e:  # noqa: BLE001
            print(f"[nansen] {address}: {e}")
            return {}

        out: Dict[int, float] = {}
        for w in payload.get("windows", []):
            flows = w.get("flows_by_label", {}) or {}
            total = sum(float(v) for v in flows.values())
            agent = sum(float(v) for k, v in flows.items() if k in self.AGENT_LABELS)
            if total <= 0.0:
                continue
            ts = w.get("t") or w.get("time") or w.get("start")
            if ts is None:
                continue
            ts_s = str(ts).replace("Z", "+00:00")
            try:
                t_parsed = datetime.fromisoformat(ts_s)
                if t_parsed.tzinfo is None:
                    t_parsed = t_parsed.replace(tzinfo=timezone.utc)
                hour_unix = int(t_parsed.timestamp())
            except (TypeError, ValueError):
                continue
            out[hour_unix] = agent / total
        return out


__all__ = ["NansenClient"]


