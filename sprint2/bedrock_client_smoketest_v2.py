"""
Bedrock client smoke test — v2 with correct class name LLMClientConfig.

Runs three checks:
  1. Raw boto3 invoke with the inference profile ID
  2. BedrockLLMClient (from common.abm.llm_client) direct invoke
  3. End-to-end LLMAgentSimulator with use_mock_llm=False
     and post-run assertion that cost > 0 (i.e., Bedrock was actually called)

Run from repo root:
    python3 sprint2/bedrock_client_smoketest_v2.py
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import json
import traceback


def step1_raw_boto3():
    print("=" * 70)
    print("STEP 1: Raw boto3 invoke with us.anthropic.claude-opus-4-6-v1")
    print("=" * 70)
    import boto3
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    try:
        response = client.invoke_model(
            modelId="us.anthropic.claude-opus-4-6-v1",
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "Reply with exactly: hello"}]
            })
        )
        body = json.loads(response["body"].read())
        print(f"  [PASS] reply: {body['content'][0]['text']!r}")
        print(f"  [PASS] tokens: {body['usage']}")
        return True
    except Exception as e:
        print(f"  [FAIL] {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def step2_bedrock_client_class():
    print()
    print("=" * 70)
    print("STEP 2: BedrockLLMClient class direct invoke")
    print("=" * 70)
    try:
        from common.abm.llm_client import BedrockLLMClient, LLMClientConfig
    except ImportError as e:
        print(f"  [FAIL] cannot import: {e}")
        traceback.print_exc()
        return False

    try:
        cfg = LLMClientConfig(
            model_id="us.anthropic.claude-opus-4-6-v1",
            region_name="us-east-1",
            cache_enabled=False,    # disable cache to force a real call
            cost_ledger_path=None,  # don't pollute ledger
        )
        client = BedrockLLMClient(cfg)
        print(f"  [OK] BedrockLLMClient constructed with model_id={cfg.model_id}")
    except Exception as e:
        print(f"  [FAIL] cannot construct: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False

    try:
        out = client.invoke(
            system="You are a brief assistant.",
            messages=[{"role": "user", "content": "Reply with exactly: hello"}],
            max_tokens=20,
        )
        print(f"  [OK] invoke returned, type={type(out).__name__}")
        if isinstance(out, dict):
            print(f"  [OK] keys: {list(out.keys())}")
            text = out.get("text") or out.get("content") or out.get("response", "")
            cost = out.get("cost_usd", -1.0)
            cached = out.get("cached", False)
            print(f"  [OK] text:   {text!r}")
            print(f"  [OK] cost:   ${cost:.6f}")
            print(f"  [OK] cached: {cached}")
            if cost <= 0 and not cached:
                print(f"  [WARN] cost is 0 and not cached — something fishy")
                return False
            return True
        elif isinstance(out, str):
            print(f"  [OK] returned str: {out!r}")
            return True
        return False
    except Exception as e:
        print(f"  [FAIL] invoke failed: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def step3_end_to_end_simulator():
    print()
    print("=" * 70)
    print("STEP 3: LLMAgentSimulator end-to-end with use_mock_llm=False")
    print("=" * 70)
    try:
        from common.abm.llm_agent import (
            LLMAgentSimulator,
            LLMAgentSimulatorConfig,
            SemanticCacheConfig,
        )
        from common.abm.llm_market_clearing import MarketClearingConfig
        from common.abm.llm_client import LLMClientConfig
    except ImportError as e:
        print(f"  [FAIL] cannot import simulator: {e}")
        traceback.print_exc()
        return False

    cfg = LLMAgentSimulatorConfig(
        N=5,
        T=15,
        decision_interval=5,
        use_mock_llm=False,
        log_every=5,
        market_cfg=MarketClearingConfig(),
        cache_cfg=SemanticCacheConfig(enabled=False),  # force real calls
        llm_cfg=LLMClientConfig(
            model_id="us.anthropic.claude-opus-4-6-v1",
            region_name="us-east-1",
            cache_enabled=False,
            cost_ledger_path=None,
            max_tokens=64,
        ),
    )
    print(f"  [OK] config: N={cfg.N} T={cfg.T} K={cfg.decision_interval}")
    print(f"             expecting roughly {cfg.N * (cfg.T // cfg.decision_interval)} LLM calls")
    print(f"             estimated cost: ~$0.10–0.30")
    print()
    print("  running simulation...")

    try:
        sim = LLMAgentSimulator(cfg)
        out = sim.simulate()
    except Exception as e:
        print(f"  [FAIL] simulation crashed: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False

    stats = out.get("llm_stats", {})
    cost = stats.get("cumulative_cost_usd", 0.0)
    n_calls = stats.get("n_calls", 0)
    cache_hit_rate = stats.get("cache_hit_rate", -1)

    print(f"  [DONE] cumulative_cost_usd: ${cost:.4f}")
    print(f"  [DONE] n_calls:             {n_calls}")
    print(f"  [DONE] cache_hit_rate:      {cache_hit_rate:.1%}")

    import numpy as np
    actions = out.get("action_history")
    if actions is not None:
        unique, counts = np.unique(actions, return_counts=True)
        print(f"  [DONE] action distribution: {dict(zip(unique.tolist(), counts.tolist()))}")

    if cost > 0:
        print()
        print("  [PASS] cost > 0 — Bedrock was actually called.")
        return True
    else:
        print()
        print("  [FAIL] cost == $0.00 — silent fallback bug confirmed.")
        print("         Even though use_mock_llm=False, the simulator never")
        print("         actually called Bedrock. This is in llm_agent.py's")
        print("         _decide_actions_for_step() — needs the patch.")
        return False


def main():
    print("Bedrock smoke test v2 — three layers")
    print()
    s1 = step1_raw_boto3()
    s2 = step2_bedrock_client_class()
    s3 = step3_end_to_end_simulator()
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  raw boto3 (step 1):        {'PASS' if s1 else 'FAIL'}")
    print(f"  BedrockLLMClient (step 2): {'PASS' if s2 else 'FAIL'}")
    print(f"  Simulator e2e (step 3):    {'PASS' if s3 else 'FAIL'}")
    print()
    if s1 and s2 and s3:
        print("  All three pass. LLM-agent simulator is healthy.")
        sys.exit(0)
    elif s1 and s2 and not s3:
        print("  Steps 1+2 pass, step 3 fails => silent fallback in LLMAgentSimulator.")
        print("  Apply the patch: llm_agent_failload_patch.py")
        sys.exit(3)
    elif s1 and not s2:
        print("  Step 1 pass, step 2 fails => bug in BedrockLLMClient itself")
        print("  (not the silent-fallback we expected). Send the FAIL trace.")
        sys.exit(2)
    else:
        print("  Step 1 fails => credentials / model access / network issue.")
        sys.exit(1)


if __name__ == "__main__":
    main()