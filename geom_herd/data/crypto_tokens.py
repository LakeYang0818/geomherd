"""
Default token registry for Nansen (chain + contract) used by experiment 04.

Extend ``TOKENS`` for additional coverage; addresses must match Nansen's
expected chain namespace.
"""

from __future__ import annotations

from typing import Dict

TOKENS: Dict[str, Dict[str, str]] = {
    "BTC": {"chain": "ethereum", "address": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599"},  # WBTC
    "ETH": {"chain": "ethereum", "address": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"},  # WETH
    "SOL": {"chain": "solana", "address": "So11111111111111111111111111111111111111112"},
    "BNB": {"chain": "bsc", "address": "0xbb4cdb9cbd36b01bd1cbaebf2de08d9173bc095c"},
    "ARB": {"chain": "arbitrum", "address": "0x912ce59144191c1204e64559fe8253a0e49e6548"},
    "OP": {"chain": "optimism", "address": "0x4200000000000000000000000000000000000042"},
    "AVAX": {"chain": "avalanche", "address": "0xb31f66aa3c1e785363f0875a1b74e27b85fd66c7"},
    "LINK": {"chain": "ethereum", "address": "0x514910771af9ca656af840dff83e8264ecf986ca"},
    "UNI": {"chain": "ethereum", "address": "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984"},
    "DOGE": {"chain": "bsc", "address": "0xba2ae424d960c26247dd6c32edc70b295c744c43"},
    "XRP": {"chain": "bsc", "address": "0x1d2f0da169ceb9fc7b3144628db156f3f6c60dbe"},
}

__all__ = ["TOKENS"]


