"""
llm_agents.py
=============

LLM-in-the-loop trading agents, powered by AWS Bedrock (optional).

Lets the ABM simulate a population with a tunable share of "real" LLM
agents alongside O(n) vector agents. The headline value of this module
is closing the empirical loop of the paper: instead of *assuming* that
LLM-backed agents would produce strongly-coupled behavior, we run them
and measure it.

Design choices (deliberate, opinionated):
  1. The LLM is asked for *direction + conviction*, not dollar sizing.
     Sizing is applied downstream by the ABM, just like for O(n) agents.
  2. Prompts are kept deliberately short and shared across agents.
     "Shared substrate => strong coupling" is the thesis; don't fight it
     with diverse prompts. The ``prompt_family`` knob exposes it explicitly.
  3. Calls are synchronous per step. Budget LLM calls: roughly
     ``(n_steps - lookback) * len(llm_idx)`` per trajectory.

Env / IAM
---------
``AWS_REGION`` or default ``us-east-1``. IAM: ``bedrock:InvokeModel`` on the
chosen foundation model.

Requires ``boto3`` (install separately or via ``pip install boto3``).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# 1.  Bedrock client wrapper
# ---------------------------------------------------------------------------


@dataclass
class BedrockLLM:
    """Thin wrapper around boto3 ``bedrock-runtime``.

    Default model id is a widely available Claude 3 Haiku on Bedrock; override
    ``model_id`` for Opus / Sonnet or other families that use the same
    Messages-style JSON body.
    """

    model_id: str = "anthropic.claude-3-haiku-20240307-v1:0"
    region: str = "us-east-1"
    max_tokens: int = 64
    temperature: float = 0.3

    def __post_init__(self) -> None:
        import boto3  # type: ignore[import-untyped]

        region = (
            os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or self.region
        )
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def invoke(self, system: str, user: str) -> str:
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        resp = self._client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        payload = json.loads(resp["body"].read())
        parts = payload.get("content", [])
        return "".join(p.get("text", "") for p in parts if p.get("type") == "text")


# ---------------------------------------------------------------------------
# 2.  LLM trader: maps recent returns -> signed action
# ---------------------------------------------------------------------------

PROMPT_FAMILIES: Dict[str, str] = {
    "plain": (
        "You are a short-horizon trading agent. Given the last 16 hourly returns "
        "of an asset (in %), output a trading decision for the next hour.\n"
        "Respond with ONLY: a number in [-1, 1] where -1 is max short, "
        "+1 is max long, 0 is flat. No explanation."
    ),
    "momentum-biased": (
        "You are a momentum-biased trading agent. Given 16 hourly returns, "
        "lean into the prevailing trend unless there is clear reversal. "
        "Respond with ONLY a number in [-1, 1]."
    ),
    "meanrev-biased": (
        "You are a mean-reversion-biased trading agent. Given 16 hourly returns, "
        "fade extreme moves. Respond with ONLY a number in [-1, 1]."
    ),
}


@dataclass
class LLMAgentConfig:
    """Per-agent-type settings."""

    llm: BedrockLLM
    prompt_family: str = "plain"
    max_retries: int = 2
    retry_sleep_sec: float = 0.5

    @property
    def system_prompt(self) -> str:
        return PROMPT_FAMILIES[self.prompt_family]


class LLMTrader:
    """A single LLM trading agent. Stateless between steps (by design)."""

    def __init__(self, config: LLMAgentConfig) -> None:
        self.config = config

    def decide(self, recent_returns_pct: np.ndarray) -> float:
        user = (
            "Last 16 hourly returns (%): "
            + ", ".join(f"{r:+.2f}" for r in recent_returns_pct.tolist())
        )
        for attempt in range(self.config.max_retries + 1):
            try:
                text = self.config.llm.invoke(system=self.config.system_prompt, user=user)
                return _parse_signed_float(text)
            except Exception as e:  # noqa: BLE001
                if attempt >= self.config.max_retries:
                    print(f"[llm] giving up after {attempt + 1} tries: {e}")
                    return 0.0
                time.sleep(self.config.retry_sleep_sec * (attempt + 1))
        return 0.0


def _parse_signed_float(text: str) -> float:
    """Grab the first signed float in the response."""
    import re

    m = re.search(r"[-+]?\d*\.?\d+", text)
    if not m:
        return 0.0
    try:
        return float(np.clip(float(m.group(0)), -1.0, 1.0))
    except ValueError:
        return 0.0


# ---------------------------------------------------------------------------
# 3.  Population glue — LLM overrides on a subset of assets
# ---------------------------------------------------------------------------

_LOOKBACK = 16


class LLMAugmentedABM:
    """O(n) ABM where a random subset of *assets* uses LLM-signed returns.

    ``llm_fraction`` sets the fraction of assets (channels) whose post-step
    return is overwritten using a Bedrock call; coupling and clearing remain
    the standard :class:`~geom_herd.abm.on_vector_abm.OnVectorABM` dynamics.
    """

    def __init__(
        self,
        *,
        n_assets: int = 8,
        kappa: float = 8.0,
        llm_fraction: float = 0.25,
        n_noise: int = 120,
        llm: Optional[BedrockLLM] = None,
        prompt_family: str = "plain",
        seed: int = 0,
    ) -> None:
        if not 0.0 <= llm_fraction <= 1.0:
            raise ValueError("llm_fraction must lie in [0, 1]")
        self.n_assets = int(n_assets)
        self.kappa = float(kappa)
        self.llm_fraction = float(llm_fraction)
        self.n_noise = int(n_noise)
        self.seed = int(seed)
        self._llm_override = llm
        self.prompt_family = str(prompt_family)

        n_llm = int(round(self.n_assets * self.llm_fraction))
        n_llm = min(max(n_llm, 0), self.n_assets)
        rng = np.random.default_rng(seed)
        if n_llm == 0:
            self.llm_idx: np.ndarray = np.array([], dtype=int)
        else:
            self.llm_idx = np.sort(rng.choice(self.n_assets, size=n_llm, replace=False))

    def simulate(self, n_steps: int) -> np.ndarray:
        """Run ``n_steps`` with ``_LOOKBACK`` pure ABM warmup then LLM overrides."""
        from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams

        if n_steps <= _LOOKBACK:
            raise ValueError(f"n_steps must exceed lookback={_LOOKBACK}, got {n_steps}")

        params = OnVectorABMParams(
            N_noise=self.n_noise,
            N_fund=max(5, self.n_noise // 10),
            n_assets=self.n_assets,
            T=n_steps,
            kappa=self.kappa,
            kappa_dynamic=False,
            seed=self.seed,
            n_metropolis_steps=3,
        )
        base = OnVectorABM(params)

        if self.llm_idx.size == 0:
            out = np.zeros((n_steps, self.n_assets), dtype=np.float64)
            for t in range(n_steps):
                out[t] = base.step()
            return out

        llm = self._llm_override or BedrockLLM()
        trader = LLMTrader(LLMAgentConfig(llm=llm, prompt_family=self.prompt_family))

        returns = np.zeros((n_steps, self.n_assets), dtype=np.float64)
        for t in range(_LOOKBACK):
            returns[t] = base.step()
        for t in range(_LOOKBACK, n_steps):
            step_ret = np.asarray(base.step(), dtype=float).copy()
            for i in self.llm_idx:
                rec = returns[t - _LOOKBACK : t, i] * 100.0
                signed = trader.decide(rec.astype(float))
                scale = float(np.std(rec) / 100.0 + 1e-6)
                step_ret[i] = float(signed) * scale
            returns[t] = step_ret
        return returns


__all__ = [
    "BedrockLLM",
    "LLMAgentConfig",
    "LLMTrader",
    "LLMAugmentedABM",
    "PROMPT_FAMILIES",
]


