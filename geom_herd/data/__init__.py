"""
geom_herd.data
==============

Phase C data layer.  Contains:

  • base.py       — AdapterMode, DataAdapter Protocol, typed records
  • cache.py      — DiskCache (content-addressable JSON cache)
  • coinglass.py     — first concrete adapter (crypto perp funding, OI, liqs)
  • nansen.py        — optional label-flow helper for agent-fraction calibration
  • binance_spot.py  — public Binance USDT klines (urllib)
  • crypto_tokens.py — default chain/address table for experiment 04

See RUN.md §13–§15 for configuration, cache layout, and Coinglass usage.
"""
from geom_herd.data.base import (
    AdapterMode,
    DataAdapter, BaseAdapter,
    DataAdapterError, CacheMissError, RateLimitError,
    UpstreamError, AuthError, SchemaError, StaleFeedError,
    BarData, FundingData, OpenInterestData, LiquidationData,
    NewsItem, WalletFlow,
    utc_now, require_utc,
)
from geom_herd.data.cache import DiskCache, CacheEntry, cache_key, canonical_params
from geom_herd.data.binance_spot import fetch_hourly_klines_usdt
from geom_herd.data.coinglass import CoinglassAdapter
from geom_herd.data.crypto_tokens import TOKENS
from geom_herd.data.nansen import NansenClient

__all__ = [
    "AdapterMode",
    "DataAdapter", "BaseAdapter",
    "DataAdapterError", "CacheMissError", "RateLimitError",
    "UpstreamError", "AuthError", "SchemaError", "StaleFeedError",
    "BarData", "FundingData", "OpenInterestData", "LiquidationData",
    "NewsItem", "WalletFlow",
    "utc_now", "require_utc",
    "DiskCache", "CacheEntry", "cache_key", "canonical_params",
    "CoinglassAdapter",
    "NansenClient",
    "TOKENS",
    "fetch_hourly_klines_usdt",
]


