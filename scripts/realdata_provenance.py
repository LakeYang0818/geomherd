
"""Is the on-chain data real, is it usable, and is there more than one event?

    python scripts/realdata_provenance.py \
        --actions data/onchain/3pool_actions.csv \
        --prices  data/onchain/prices_external.csv

**Run this before anything that will be described as a historical result.**

`tools/make_synthetic_depeg.py` writes CSVs in "EXACTLY the CSV schema the real
Dune/BigQuery pull must produce", with ground truth baked in: informed wallets
begin coordinated dumping at 2023-03-10 19:00 UTC and the external price breaks
at 2023-03-11 01:00, so the true action-to-price lead is 360 minutes by
construction. That file exists so the pipeline can be validated with no
credentials, and it is exactly right for that.

It is also the most dangerous artifact in the repository. Run E17 on it and the
pipeline will recover a 360-minute lead, the plot will look like a textbook
early warning, and nothing on screen will say the episode was generated rather
than observed. Compounding it, `E17_realdata_retrospective/run.py` silently
falls back to `_proxy_curvature` -- which is not curvature -- when the geometry
import fails, and records that only in a `summary.json` field. Two quiet
failures that multiply into a headline.

Four checks, in the order that can stop you:

  1. PROVENANCE  -- fingerprints of the synthetic generator
  2. SCALE       -- wallets, buckets, activity rate
  3. GRAPH       -- would the agreement graph carry anything at this sparsity (M-8)
  4. EVENTS      -- how many independent stress episodes, not how many rows

Check 4 is the one that decides whether a paper claim is available. A single
depeg is an illustration. AUROC over one event is not defined, and a lead
measured on one episode has no sampling distribution however tight the block
bootstrap looks.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# The generator's signatures, from tools/make_synthetic_depeg.py.
SYNTH_START = pd.Timestamp("2023-03-08 00:00", tz="UTC")
SYNTH_END = pd.Timestamp("2023-03-13 12:00", tz="UTC")
SYNTH_ONSET_ACTIONS = pd.Timestamp("2023-03-10 19:00", tz="UTC")
SYNTH_ONSET_PRICE = pd.Timestamp("2023-03-11 01:00", tz="UTC")
SYNTH_WALLET_RE = re.compile(r"^0x[0-9a-f]{9}(a{20,}|b{20,})", re.I)


def _hdr(t: str) -> None:
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def check_provenance(acts: pd.DataFrame) -> dict:
    """Fingerprint the synthetic generator. Any hit means the data is generated."""
    flags = {}
    w = acts["wallet"].astype(str)
    uniq = w.drop_duplicates()
    flags["wallets_match_generator_pattern"] = float(
        uniq.str.match(SYNTH_WALLET_RE).mean())
    t = pd.to_datetime(acts["block_time"], utc=True, errors="coerce")
    flags["t_min"] = str(t.min())
    flags["t_max"] = str(t.max())
    flags["span_matches_generator"] = bool(
        abs((t.min() - SYNTH_START).total_seconds()) < 3600
        and abs((t.max() - SYNTH_END).total_seconds()) < 3600)
    # The generator draws burst offsets from a gamma, so post-onset activity is
    # sharply clustered in a way an organic episode rarely is.
    post = t[(t >= SYNTH_ONSET_ACTIONS) & (t <= SYNTH_ONSET_PRICE)]
    flags["frac_actions_in_generator_burst_window"] = float(len(post) / max(len(t), 1))
    flags["n_unique_wallets"] = int(uniq.size)
    hits = (flags["wallets_match_generator_pattern"] > 0.5,
            flags["span_matches_generator"])
    flags["verdict"] = ("SYNTHETIC" if any(hits)
                        else "no generator fingerprint found")
    return flags


def check_scale(acts: pd.DataFrame, bucket_minutes: int) -> dict:
    t = pd.to_datetime(acts["block_time"], utc=True, errors="coerce")
    span_min = (t.max() - t.min()).total_seconds() / 60.0
    n_buckets = int(span_min // bucket_minutes) + 1
    per_wallet = acts.groupby("wallet").size()
    return {
        "n_rows": int(len(acts)),
        "n_wallets": int(per_wallet.size),
        "n_buckets": n_buckets,
        "median_actions_per_wallet": float(per_wallet.median()),
        "wallets_with_ge_3_actions": int((per_wallet >= 3).sum()),
        "mean_actions_per_bucket": float(len(acts) / max(n_buckets, 1)),
        # Share of (wallet, bucket) cells that carry any action at all. This is
        # the number M-8 is about: the CWS substrate has a dense action stream
        # and an on-chain pool does not.
        "cell_activity_rate": float(len(acts) / max(per_wallet.size * n_buckets, 1)),
    }


def check_graph_feasibility(acts: pd.DataFrame, bucket_minutes: int,
                            window: int, threshold: float,
                            n_action_codes: int = 10) -> dict:
    """Would the agreement graph carry information, or saturate at this sparsity?

    Two numbers decide it. The chance agreement between two independent wallets
    drawing the observed action marginal must sit strictly BELOW the
    sparsification threshold, or edges are being retained by coincidence. And
    the share of window cells that are active must be high enough that
    `coactive_agreement` has something to condition on.
    """
    t = pd.to_datetime(acts["block_time"], utc=True, errors="coerce")
    bucket = ((t - t.min()).dt.total_seconds() // (bucket_minutes * 60)).astype(int)
    code = acts.get("action_code")
    if code is None:
        # Fall back to a direction proxy so the screen still runs pre-encoding.
        et = acts.get("event_type", pd.Series(["x"] * len(acts))).astype(str)
        code = pd.factorize(et)[0] % max(n_action_codes - 1, 1) + 1
    code = np.asarray(code)
    p = np.bincount(code[code > 0], minlength=n_action_codes).astype(float)
    p = p / max(p.sum(), 1.0)
    collision = float((p ** 2).sum())

    n_w = acts["wallet"].nunique()
    n_b = int(bucket.max()) + 1
    active_cells = acts.groupby(["wallet", bucket]).size().size
    activity = active_cells / max(n_w * n_b, 1)
    # Expected unconditional agreement over a window: both active AND same code.
    expected_agreement = activity * activity * collision
    return {
        "collision_probability": collision,
        "cell_activity_rate": float(activity),
        "expected_window_agreement": float(expected_agreement),
        "threshold": float(threshold),
        "unconditional_graph_viable": bool(expected_agreement < threshold),
        "verdict": ("unconditional agreement is far below the threshold: use "
                    "edge_semantic='coactive_agreement', not the binary default"
                    if expected_agreement < 0.2 * threshold else
                    "unconditional agreement is comparable to the threshold: "
                    "check for a saturated graph before trusting any signal"),
    }


def check_events(prices: pd.DataFrame, peg_asset: str, peg_target: float,
                 bps: float, min_gap_hours: float = 24.0) -> dict:
    """How many INDEPENDENT stress episodes, not how many rows."""
    cols = {c.strip().lower(): c for c in prices.columns}
    tcol = cols.get("timestamp") or cols.get("block_time") or list(prices.columns)[0]
    pcol = cols.get(peg_asset.lower())
    if pcol is None:
        num = prices.select_dtypes("number").columns
        pcol = num[0] if len(num) else None
    if pcol is None:
        return {"error": f"no numeric price column; columns={list(prices.columns)}"}
    t = pd.to_datetime(prices[tcol], utc=True, errors="coerce")
    dev = (prices[pcol].astype(float) - peg_target).abs() / peg_target * 1e4
    over = dev.values > bps
    idx = np.flatnonzero(over)
    episodes = 0
    last = None
    starts = []
    for i in idx:
        ti = t.iloc[i]
        if last is None or (ti - last).total_seconds() / 3600.0 > min_gap_hours:
            episodes += 1
            starts.append(str(ti))
        last = ti
    return {"n_rows": int(len(prices)), "price_column": str(pcol),
            "max_deviation_bps": float(np.nanmax(dev.values)),
            "n_crossings": int(over.sum()),
            "n_independent_episodes": episodes,
            "episode_starts": starts[:10],
            "verdict": ("one episode: this is an illustration, not evidence. "
                        "AUROC is undefined over a single event and a lead has "
                        "no sampling distribution. Add pools and episodes."
                        if episodes <= 1 else
                        f"{episodes} episodes: a window-level design is "
                        "available, with episode-clustered resampling.")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--actions", default="data/onchain/3pool_actions.csv")
    ap.add_argument("--prices", default="data/onchain/prices_external.csv")
    ap.add_argument("--bucket-minutes", type=int, default=10)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--peg-asset", default="usdc_usd")
    ap.add_argument("--peg-target", type=float, default=1.0)
    ap.add_argument("--depeg-bps", type=float, default=50.0)
    a = ap.parse_args(argv)

    ap_, pp_ = Path(a.actions), Path(a.prices)
    if not ap_.exists() or not pp_.exists():
        print(f"missing input: {ap_ if not ap_.exists() else pp_}")
        return 2
    acts = pd.read_csv(ap_)
    acts.columns = [c.strip().lower() for c in acts.columns]
    prices = pd.read_csv(pp_)

    _hdr("CHECK 1  provenance -- generated or observed?")
    prov = check_provenance(acts)
    for k, v in prov.items():
        print(f"  {k:42s} {v}")
    if prov["verdict"] == "SYNTHETIC":
        print("\n  *** This is the output of tools/make_synthetic_depeg.py. ***")
        print("  It has a 360-minute action-to-price lead baked in, so the "
              "pipeline WILL recover one.")
        print("  That is a valid plumbing test and it is not a historical "
              "result. Do not describe it as one,")
        print("  and do not put it in a figure without SYNTHETIC in the caption.")

    _hdr("CHECK 2  scale")
    sc = check_scale(acts, a.bucket_minutes)
    for k, v in sc.items():
        print(f"  {k:42s} {v}")

    _hdr("CHECK 3  would the agreement graph carry anything? (M-8)")
    gf = check_graph_feasibility(acts, a.bucket_minutes, a.window, a.threshold)
    for k, v in gf.items():
        print(f"  {k:42s} {v}")
    print("\n  The CWS substrate has a dense action stream; a liquidity pool "
          "does not. The binary edge semantic counts mutual\n  inactivity as "
          "agreement unless include_null_action is False, and on a "
          "97%-inactive stream that builds a complete\n  graph carrying no "
          "information. This is the untested path the whole real-data track "
          "depends on.")

    _hdr("CHECK 4  how many INDEPENDENT episodes?")
    ev = check_events(prices, a.peg_asset, a.peg_target, a.depeg_bps)
    for k, v in ev.items():
        print(f"  {k:42s} {v}")

    _hdr("GO / NO-GO")
    synthetic = prov["verdict"] == "SYNTHETIC"
    one_event = ev.get("n_independent_episodes", 0) <= 1
    if synthetic:
        print("  NO-GO for a historical claim. The data is generated. Use it to "
              "validate the pipeline, then pull real CSVs.")
    elif one_event:
        print("  NO-GO for a statistical claim, GO for a case study. One episode "
              "supports a figure and a narrative, not an AUROC.")
        print("  To get a claim: add pools and episodes (USDC Mar-2023, UST "
              "May-2022, stETH Jun-2022, USDT Oct-2022) so the design is "
              "window-level with episode-clustered resampling.")
    else:
        print("  GO. Run the same audit protocol used on the simulation: "
              "conditional refinement against density, full-family increment, "
              "bootstrap and Holm.")
    print("\n  Whatever you run, check `summary.json['geometry_backend']` "
          "afterwards. E17 falls back to `_proxy_curvature`, which is not "
          "curvature,\n  and reports it only in that field.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


