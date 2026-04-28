"""Public Binance spot klines (no API key) via urllib."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import List
from urllib import error as urllib_error, parse as urllib_parse, request as urllib_request

import numpy as np

_DEFAULT_BASE = "https://api.binance.com"
_TIMEOUT_S = 20.0


def fetch_hourly_klines_usdt(
    symbol_base: str,
    t0: datetime,
    t1: datetime,
    *,
    interval: str = "1h",
    base_url: str = _DEFAULT_BASE,
) -> np.ndarray:
    """Fetch klines for ``{symbol_base}USDT``.

    Returns
    -------
    ndarray, shape (T, 4)
        Columns: ``open_time_ms``, open, close, volume (float).
    """
    sym = f"{symbol_base.upper()}USDT"
    out: List[List[float]] = []
    cursor_ms = int(t0.timestamp() * 1000)
    end_ms = int(t1.timestamp() * 1000)
    while cursor_ms < end_ms:
        q = urllib_parse.urlencode(
            {
                "symbol": sym,
                "interval": interval,
                "startTime": cursor_ms,
                "endTime": end_ms,
                "limit": 1000,
            }
        )
        url = f"{base_url.rstrip('/')}/api/v3/klines?{q}"
        req = urllib_request.Request(url, headers={"accept": "application/json"}, method="GET")
        try:
            with urllib_request.urlopen(req, timeout=_TIMEOUT_S) as resp:
                batch = json.loads(resp.read().decode("utf-8"))
        except urllib_error.HTTPError as e:
            raise RuntimeError(f"binance HTTP {e.code}: {e.read()[:200]!r}") from None
        except urllib_error.URLError as e:
            raise RuntimeError(f"binance URL error: {e}") from None
        if not batch:
            break
        out.extend(batch)
        cursor_ms = int(batch[-1][0]) + 1
        time.sleep(0.05)
    if not out:
        return np.zeros((0, 4), dtype=np.float64)
    arr = np.array(
        [[float(x[0]), float(x[1]), float(x[4]), float(x[5])] for x in out],
        dtype=np.float64,
    )
    return arr


__all__ = ["fetch_hourly_klines_usdt"]


