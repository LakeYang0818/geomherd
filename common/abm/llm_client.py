from __future__ import annotations

import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Lazy import boto3 so unit tests / smoke checks don't require AWS creds
_boto3 = None
_botocore = None


def _ensure_boto3():
    global _boto3, _botocore
    if _boto3 is None:
        try:
            import boto3 as _b
            import botocore as _bc
            _boto3 = _b
            _botocore = _bc
        except ImportError as e:
            raise RuntimeError(
                "boto3 is required for BedrockLLMClient. "
                "Install via `pip install boto3 botocore`."
            ) from e
    return _boto3, _botocore


def _messages_for_converse(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Map ``[{"role","content": str}]`` to Bedrock ``Converse`` message shapes."""
    return [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages]


def _converse_response_text(resp: Dict[str, Any]) -> str:
    blocks = resp.get("output", {}).get("message", {}).get("content", [])
    return "".join(b.get("text", "") for b in blocks if "text" in b)


def _transient_retryable(exc: BaseException) -> bool:
    """True when Bedrock/HTTP may succeed if we backoff and retry."""
    msg = str(exc).lower()
    cls = type(exc).__name__.lower()
    hints = (
        "throttl",
        "too many requests",
        "rate exceed",
        "timeout",
        "timed out",
        "429",
        "502",
        "503",
        "504",
        "500",
        "connection was closed",
        "connection closed",
        "remote end closed",
        "connection aborted",
        "connection reset",
        "broken pipe",
        "endpointconnection",
        "could not connect",
        "bad gateway",
        "service unavailable",
        "slowdown",
        "try again",
    )
    if any(h in msg for h in hints):
        return True
    if any(
        h in cls
        for h in ("timeout", "connectionclosed", "connectionerror", "protocolerror")
    ):
        return True
    try:
        from botocore.exceptions import (
            ClientError,
            ConnectionClosedError,
            EndpointConnectionError,
            ReadTimeoutError,
        )

        if isinstance(exc, (ConnectionClosedError, EndpointConnectionError, ReadTimeoutError)):
            return True
        if isinstance(exc, ClientError):
            code = exc.response.get("Error", {}).get("Code", "")
            if code in (
                "ThrottlingException",
                "TooManyRequestsException",
                "ServiceUnavailable",
                "InternalServerException",
                "RequestTimeout",
            ):
                return True
    except ImportError:
        pass
    return False


# =============================================================================
# Default model registry
# =============================================================================

DEFAULT_MODEL = "us.anthropic.claude-opus-4-6-v1"

# Per-1k-token pricing (USD) — used only for the cost ledger so we can see
# spend without hitting Bedrock billing console. Updated 2026-04 from
# Bedrock public pricing. Update if Anthropic adjusts.
PRICING_PER_1K_TOKENS = {
    "us.anthropic.claude-opus-4-6-v1": {"input": 0.015, "output": 0.075},
    "us.anthropic.claude-opus-4-7-v1": {"input": 0.015, "output": 0.075},
    "us.anthropic.claude-sonnet-4-6-v1": {"input": 0.003, "output": 0.015},
    "us.anthropic.claude-haiku-4-5-v1": {"input": 0.0008, "output": 0.004},
}


# =============================================================================
# Config
# =============================================================================


@dataclass
class LLMClientConfig:
    """Bedrock client configuration."""

    model_id: str = DEFAULT_MODEL
    region_name: str = "us-east-1"
    # YAML convenience — ignored by Bedrock client (documents provider intent).
    provider: Optional[str] = None
    # Shared-credentials profile (~/.aws/config); None = default chain.
    aws_profile: Optional[str] = None
    # e.g. https://bedrock-runtime.us-east-1.vpce-xxxxx.amazonaws.com
    endpoint_url: Optional[str] = None
    max_tokens: int = 256
    temperature: float = 0.7
    # Not passed to Converse together with temperature on Claude (mutual
    # exclusion on some SKUs); kept for YAML compatibility only.
    top_p: float = 0.95
    # Retry / throttling (each attempt may include botocore's own retries)
    max_retries: int = 12
    initial_backoff_s: float = 1.0
    max_backoff_s: float = 30.0
    # Cache
    cache_dir: Optional[str] = "MAGeomHerd/cache/llm_responses"
    cache_enabled: bool = True
    # When True with on_miss='skip', disk-cache misses do not call Bedrock
    # (Sprint 2 replay — avoids throttling when prompts diverge from cache keys).
    cache_readonly: bool = False
    # ``call`` | ``skip`` — if ``skip``, cache miss returns placeholder text.
    on_miss: str = "call"
    # If True, skip the one-call Bedrock ping in LLMAgentSimulator.__init__.
    # Use for replay runs where responses come from cache_dir (cache keys include
    # model_id — mismatched model vs cache entries → misses → live API).
    skip_smoke_test: bool = False
    # Cost ledger
    cost_ledger_path: Optional[str] = "MAGeomHerd/cache/llm_cost_ledger.jsonl"
    # Parallelism
    max_workers: int = 8


# =============================================================================
# Client
# =============================================================================


class BedrockLLMClient:
    """Bedrock Runtime ``Converse`` wrapper for the LLM-agent simulator.

    Usage
    -----
    >>> client = BedrockLLMClient(LLMClientConfig())
    >>> reply = client.invoke_user(
    ...     system="You are a financial trader...",
    ...     user="What action?",
    ... )

    Batched parallel invocation
    ---------------------------
    >>> replies = client.invoke_batch(
    ...     [{"system": s, "messages": m} for s, m in pairs])
    """

    def __init__(self, cfg: Optional[LLMClientConfig] = None):
        self.cfg = cfg or LLMClientConfig()
        boto3, _ = _ensure_boto3()
        session_kw: Dict[str, Any] = {}
        if self.cfg.aws_profile:
            session_kw["profile_name"] = self.cfg.aws_profile
        session = boto3.Session(**session_kw) if session_kw else boto3.Session()
        client_kw: Dict[str, Any] = {
            "service_name": "bedrock-runtime",
            "region_name": self.cfg.region_name,
        }
        if self.cfg.endpoint_url:
            client_kw["endpoint_url"] = self.cfg.endpoint_url
        self._client = session.client(**client_kw)
        if self.cfg.cache_enabled and self.cfg.cache_dir:
            Path(self.cfg.cache_dir).mkdir(parents=True, exist_ok=True)
        if self.cfg.cost_ledger_path:
            Path(self.cfg.cost_ledger_path).parent.mkdir(
                parents=True, exist_ok=True)

        # Stats counters (read by tests)
        self.n_cache_hits = 0
        self.n_cache_misses = 0
        self.n_invocations = 0
        self.cumulative_input_tokens = 0
        self.cumulative_output_tokens = 0
        self.cumulative_cost_usd = 0.0

    # ----- Cache machinery -------------------------------------------------

    def _cache_key(self, model_id: str, system: str,
                    messages: List[Dict], temperature: float,
                    max_tokens: int) -> str:
        canonical = json.dumps({
            "model_id": model_id,
            "system": system,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return Path(self.cfg.cache_dir) / f"{key}.json"

    def _load_cached(self, key: str) -> Optional[Dict]:
        if not (self.cfg.cache_enabled and self.cfg.cache_dir):
            return None
        p = self._cache_path(key)
        if not p.exists():
            return None
        try:
            with open(p) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def _save_cached(self, key: str, response: Dict) -> None:
        if not (self.cfg.cache_enabled and self.cfg.cache_dir):
            return
        if bool(getattr(self.cfg, "cache_readonly", False)):
            return
        p = self._cache_path(key)
        try:
            with open(p, "w") as f:
                json.dump(response, f)
        except OSError:
            # Cache write failure is non-fatal
            pass

    # ----- Cost ledger -----------------------------------------------------

    def _log_cost(self, model_id: str, input_tokens: int,
                  output_tokens: int) -> float:
        prices = PRICING_PER_1K_TOKENS.get(model_id, {"input": 0.0, "output": 0.0})
        cost = (input_tokens * prices["input"]
                + output_tokens * prices["output"]) / 1000.0
        self.cumulative_input_tokens += input_tokens
        self.cumulative_output_tokens += output_tokens
        self.cumulative_cost_usd += cost
        if self.cfg.cost_ledger_path:
            entry = {
                "ts": time.time(),
                "model_id": model_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost,
                "cumulative_cost_usd": self.cumulative_cost_usd,
            }
            try:
                with open(self.cfg.cost_ledger_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")
            except OSError:
                pass
        return cost

    # ----- Single invocation ----------------------------------------------

    def invoke(self,
               system: str,
               messages: List[Dict[str, str]],
               *,
               model_id: Optional[str] = None,
               temperature: Optional[float] = None,
               max_tokens: Optional[int] = None) -> str:
        """Synchronous Bedrock ``Converse`` call (AWS-managed Claude endpoint).

        Parameters
        ----------
        system : str
            The system prompt (persona description for our use case).
        messages : list of dicts
            [{"role": "user", "content": "..."}] alternating user/assistant.
            For a single-turn call, just one user message.
        model_id, temperature, max_tokens : optional overrides per-call.

        Returns
        -------
        text : str  — assistant's reply text.
        """
        m_id = model_id or self.cfg.model_id
        T = temperature if temperature is not None else self.cfg.temperature
        max_t = max_tokens or self.cfg.max_tokens

        # Cache lookup
        key = self._cache_key(m_id, system, messages, T, max_t)
        cached = self._load_cached(key)
        if cached is not None:
            self.n_cache_hits += 1
            return cached["text"]
        self.n_cache_misses += 1

        if (
            self.cfg.cache_enabled
            and self.cfg.cache_dir
            and bool(getattr(self.cfg, "cache_readonly", False))
            and str(getattr(self.cfg, "on_miss", "call")).lower() == "skip"
        ):
            # Deterministic fallback — parsed as HOLD by LLM-agent simulator.
            return "HOLD"

        converse_messages = _messages_for_converse(messages)
        converse_kw: Dict[str, Any] = {
            "modelId": m_id,
            "messages": converse_messages,
            "inferenceConfig": {
                "maxTokens": max_t,
                "temperature": T,
            },
        }
        if system.strip():
            converse_kw["system"] = [{"text": system}]

        backoff = self.cfg.initial_backoff_s
        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries):
            try:
                resp = self._client.converse(**converse_kw)
                text = _converse_response_text(resp)
                usage = resp.get("usage") or {}
                input_tokens = int(usage.get("inputTokens", 0))
                output_tokens = int(usage.get("outputTokens", 0))
                self._log_cost(m_id, input_tokens, output_tokens)
                self.n_invocations += 1
                self._save_cached(key, {
                    "text": text,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "model_id": m_id,
                })
                return text
            except Exception as e:
                last_err = e
                if _transient_retryable(e):
                    delay = min(backoff, self.cfg.max_backoff_s)
                    delay += random.uniform(0.0, min(2.0, 0.25 * delay))
                    time.sleep(delay)
                    backoff *= 2.0
                    continue
                raise

        raise RuntimeError(
            f"Bedrock Converse failed after {self.cfg.max_retries} attempts: {last_err}"
        )

    def invoke_user(
        self,
        system: str,
        user: str,
        *,
        model_id: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Single-turn helper: one user text string → ``Converse`` user message."""
        return self.invoke(
            system=system,
            messages=[{"role": "user", "content": user}],
            model_id=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    # ----- Batched parallel invocation -------------------------------------

    def invoke_batch(
        self,
        requests: Sequence[Dict[str, Any]],
        *,
        max_workers: Optional[int] = None,
    ) -> List[str]:
        """Run many `invoke` calls in parallel.

        Parameters
        ----------
        requests : list of dicts
            Each dict has keys `system`, `messages`, and optionally
            `model_id`, `temperature`, `max_tokens`.
        max_workers : int, optional
            Default `self.cfg.max_workers`.

        Returns
        -------
        list of str — one reply per request, in the order provided.
        """
        n = len(requests)
        workers = max_workers if max_workers is not None else self.cfg.max_workers
        if workers <= 1:
            return [self.invoke(**req) for req in requests]

        replies: List[Optional[str]] = [None] * n
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(self.invoke, **req): i
                for i, req in enumerate(requests)
            }
            for fut in as_completed(futures):
                i = futures[fut]
                replies[i] = fut.result()
        return replies  # type: ignore[return-value]

    # ----- Stats -----------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        return {
            "n_invocations": self.n_invocations,
            "n_cache_hits": self.n_cache_hits,
            "n_cache_misses": self.n_cache_misses,
            "cache_hit_rate": (
                self.n_cache_hits / max(1, self.n_cache_hits + self.n_cache_misses)
            ),
            "cumulative_input_tokens": self.cumulative_input_tokens,
            "cumulative_output_tokens": self.cumulative_output_tokens,
            "cumulative_cost_usd": round(self.cumulative_cost_usd, 4),
        }


# =============================================================================
# Mock client (for tests / offline development)
# =============================================================================


class MockLLMClient:
    """In-memory mock LLM client for unit tests.

    Returns deterministic responses based on hash of the prompt — no
    boto3, no AWS account needed. Preserves the same API as
    BedrockLLMClient so test code can swap them transparently.
    """

    def __init__(self, cfg: Optional[LLMClientConfig] = None,
                 stub_actions: Optional[List[str]] = None):
        self.cfg = cfg or LLMClientConfig(cache_enabled=False)
        self.stub_actions = stub_actions or ["BUY", "SELL", "HOLD"]
        self.n_invocations = 0
        self.n_cache_hits = 0
        self.n_cache_misses = 0
        self.cumulative_input_tokens = 0
        self.cumulative_output_tokens = 0
        self.cumulative_cost_usd = 0.0

    def invoke(self, system: str, messages: List[Dict[str, str]],
                **kwargs) -> str:
        self.n_invocations += 1
        # Deterministic but varied: hash of (system, messages) → which stub
        s = system + json.dumps(messages, sort_keys=True)
        h = int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
        action = self.stub_actions[h % len(self.stub_actions)]
        return f"{action}: mock rationale (hash={h})"

    def invoke_user(self, system: str, user: str, **kwargs) -> str:
        return self.invoke(
            system=system,
            messages=[{"role": "user", "content": user}],
            **kwargs,
        )

    def invoke_batch(self, requests, **kwargs) -> List[str]:
        return [self.invoke(**r) for r in requests]

    def stats(self) -> Dict:
        return {
            "n_invocations": self.n_invocations,
            "cumulative_cost_usd": 0.0,
            "mock": True,
        }


# =============================================================================
# Smoke test (uses Mock — safe to run anywhere)
# =============================================================================


if __name__ == "__main__":
    print("[llm_client] smoke test (using MockLLMClient)")

    mock = MockLLMClient()
    system = "You are a financial trader."
    msg = [{"role": "user", "content": "Should I buy or sell?"}]
    reply = mock.invoke(system=system, messages=msg)
    print(f"   reply = {reply!r}")
    assert reply.split(":")[0] in ("BUY", "SELL", "HOLD")

    # Batch
    requests = [
        {"system": system, "messages": [{"role": "user", "content": f"q{i}"}]}
        for i in range(5)
    ]
    replies = mock.invoke_batch(requests)
    print(f"   batch n={len(replies)}, sample: {replies[0][:40]!r}")
    assert len(replies) == 5

    print(f"   stats: {mock.stats()}")

    # Optional: real Bedrock smoke test if AWS creds present and the
    # environment variable is set
    if os.environ.get("RUN_BEDROCK_SMOKE", "0") == "1":
        print("\n   running REAL Bedrock smoke test (RUN_BEDROCK_SMOKE=1)")
        cfg = LLMClientConfig(
            cache_dir=None,
            cost_ledger_path=None,
            max_tokens=64,
        )
        try:
            real = BedrockLLMClient(cfg)
            reply = real.invoke_user(
                system="You are a helpful assistant.",
                user="Say 'hello' in one word.",
            )
            print(f"   real Bedrock reply: {reply!r}")
            print(f"   real stats: {real.stats()}")
        except Exception as e:
            print(f"   Bedrock smoke test failed (expected if no AWS creds): {e}")

    print("[llm_client] smoke test PASSED")
