"""LLM client smoke tests.

* Always-on: ``MockLLMClient`` round-trip (no AWS).
* Live Bedrock: set ``RUN_BEDROCK_SMOKE=1`` (uses IAM or ``AWS_BEARER_TOKEN_BEDROCK``).
  Optional: ``BEDROCK_SMOKE_MODEL_ID`` overrides ``LLMClientConfig.model_id``.

Loaded via file path so we do not import ``common.abm`` (avoids heavy deps at
collection time).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _llm_client_mod():
    path = _ROOT / "common" / "abm" / "llm_client.py"
    name = "_geom_herd_llm_client_smoke"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mock_llm_client_invoke():
    m = _llm_client_mod()
    client = m.MockLLMClient()
    text = client.invoke(
        system="You are a trader.",
        messages=[{"role": "user", "content": "Pick BUY, SELL, or HOLD."}],
    )
    assert isinstance(text, str) and len(text) > 0
    assert text.split(":")[0] in ("BUY", "SELL", "HOLD")


@pytest.mark.skipif(
    os.environ.get("RUN_BEDROCK_SMOKE", "0") != "1",
    reason="Set RUN_BEDROCK_SMOKE=1 for a single paid Bedrock Converse call.",
)
def test_bedrock_converse_live_smoke():
    m = _llm_client_mod()
    extra = {}
    mid = os.environ.get("BEDROCK_SMOKE_MODEL_ID")
    if mid:
        extra["model_id"] = mid
    cfg = m.LLMClientConfig(
        **extra,
        cache_dir=None,
        cost_ledger_path=None,
        max_tokens=48,
    )
    client = m.BedrockLLMClient(cfg)
    text = client.invoke_user(
        system="Reply with exactly one English word, no punctuation.",
        user="Say the word hello.",
    )
    assert isinstance(text, str) and len(text.strip()) > 0
    assert client.n_invocations >= 1
