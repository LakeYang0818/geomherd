
"""Generate a synthetic de-peg episode in EXACTLY the CSV schema the real
Dune/BigQuery pull must produce.

Purpose: validate the entire substrate -> geometry -> detector chain today,
with zero credentials. When the real CSVs land they are drop-in replacements.

Ground truth baked in (so you can check the pipeline recovers it):
  - calm period, then informed wallets begin coordinated USDC-dumping at
    ONSET_ACTIONS, while the external price is still flat
  - external price only breaks later, at ONSET_PRICE
  - the true action->price lead is therefore ~LEAD_MINUTES

Usage:
    python tools/make_synthetic_depeg.py --outdir data/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2023-03-08 00:00", tz="UTC")
END = pd.Timestamp("2023-03-13 12:00", tz="UTC")
ONSET_ACTIONS = pd.Timestamp("2023-03-10 19:00", tz="UTC")  # informed flow starts
ONSET_PRICE = pd.Timestamp("2023-03-11 01:00", tz="UTC")    # external peg breaks
LEAD_MINUTES = int((ONSET_PRICE - ONSET_ACTIONS).total_seconds() // 60)


def make(outdir: Path, seed: int = 7, n_informed: int = 45, n_noise: int = 220):
    rng = np.random.default_rng(seed)
    outdir.mkdir(parents=True, exist_ok=True)

    informed = [f"0x{rng.integers(16**8, 16**9):09x}{'a'*31}"[:42] for _ in range(n_informed)]
    noise = [f"0x{rng.integers(16**8, 16**9):09x}{'b'*31}"[:42] for _ in range(n_noise)]

    rows = []
    total_minutes = int((END - START).total_seconds() // 60)

    # --- background noise traders, roughly uniform ------------------------
    for w in noise:
        for _ in range(rng.integers(4, 30)):
            t = START + pd.Timedelta(minutes=int(rng.integers(0, total_minutes)))
            sell = rng.random() < 0.5
            rows.append(_row(rng, t, w, sell))

    # --- informed wallets: calm, then sharply coordinated USDC dumping ----
    for w in informed:
        for _ in range(rng.integers(2, 8)):  # calm-period activity
            t = START + pd.Timedelta(
                minutes=int(rng.integers(0, int((ONSET_ACTIONS - START).total_seconds() // 60)))
            )
            rows.append(_row(rng, t, w, rng.random() < 0.5))

        n_burst = rng.integers(8, 26)
        for _ in range(n_burst):
            offset = rng.gamma(2.0, 55.0)  # clustered right after onset
            t = ONSET_ACTIONS + pd.Timedelta(minutes=float(offset))
            if t >= END:
                continue
            rows.append(_row(rng, t, w, sell=True, big=True))  # coordinated dump

    # --- imbalanced LP removals: the classic stress tell ------------------
    for w in rng.choice(informed, size=min(18, len(informed)), replace=False):
        t = ONSET_ACTIONS + pd.Timedelta(minutes=float(rng.gamma(2.0, 40.0)))
        if t < END:
            rows.append(
                dict(
                    block_time=t, block_number=_bn(t), tx_hash=_tx(rng), wallet=w,
                    event_type="remove_imbalance", token_in="", token_out="USDC",
                    amount_in=np.nan, amount_out=float(rng.lognormal(13, 1.1)),
                    amount_usd=float(rng.lognormal(13, 1.1)),
                )
            )

    actions = pd.DataFrame(rows).sort_values("block_time").reset_index(drop=True)
    actions.to_csv(outdir / "3pool_actions.csv", index=False)

    # --- external prices: flat, then break at ONSET_PRICE -----------------
    grid = pd.date_range(START, END, freq="5min", tz="UTC")
    mins_after = np.asarray((grid - ONSET_PRICE).total_seconds(), dtype=float) / 60.0
    # Hard-gated at ONSET_PRICE: the peg is genuinely FLAT before it, so the
    # measured lead is not an artifact of a slow ramp bleeding into the past.
    depth = 0.125 / (1 + np.exp(-(mins_after - 150) / 90.0))
    depth = np.where(mins_after < 0, 0.0, depth)
    recovery = 0.125 / (1 + np.exp(-(mins_after - 2400) / 240.0))
    recovery = np.where(mins_after < 0, 0.0, recovery)
    usdc = 1.0 - depth + recovery
    usdc += rng.normal(0, 0.0006, len(grid))
    usdc = np.clip(np.asarray(usdc, dtype=float), 0.80, 1.01)

    dai = 1.0 - 0.55 * (1.0 - usdc) + rng.normal(0, 0.0009, len(grid))  # contagion
    usdt = 1.0 + 0.20 * (1.0 - usdc).clip(0) + rng.normal(0, 0.0006, len(grid))

    pd.DataFrame(
        {"time": grid, "usdc_usd": usdc, "usdt_usd": usdt, "dai_usd": dai}
    ).to_csv(outdir / "prices_external.csv", index=False)

    print(f"wrote {outdir/'3pool_actions.csv'}   rows={len(actions)}  wallets={actions.wallet.nunique()}")
    print(f"wrote {outdir/'prices_external.csv'} rows={len(grid)}")
    print(f"\nGROUND TRUTH")
    print(f"  informed-action onset : {ONSET_ACTIONS}")
    print(f"  external price onset  : {ONSET_PRICE}")
    print(f"  true lead             : {LEAD_MINUTES} minutes")
    print(f"  min usdc_usd          : {usdc.min():.4f}")



def _write_provenance(outdir: Path, seed: int) -> None:
    """Leave an unmissable marker beside generated CSVs.

    The generator writes the exact schema a real pull must produce, with a known
    lead baked in. Without a marker on disk, a retrospective run on this data
    recovers that lead, plots like a textbook early warning, and nothing on
    screen says the episode was generated. The screen in
    `scripts/realdata_provenance.py` is the go/no-go; this is the tripwire that
    makes the screen's job possible.
    """
    import json
    payload = {
        "synthetic": True,
        "generator": "tools/make_synthetic_depeg.py",
        "seed": seed,
        "ground_truth": {
            "informed_action_onset": str(ONSET_ACTIONS),
            "external_price_onset": str(ONSET_PRICE),
            "true_lead_minutes": LEAD_MINUTES,
        },
        "warning": ("Generated data with a known lead. Any result computed on "
                    "these files is a pipeline check, never a historical "
                    "finding."),
    }
    (outdir / "SYNTHETIC_PROVENANCE.json").write_text(json.dumps(payload, indent=2))
    print("\n" + "!" * 72)
    print("!! SYNTHETIC EPISODE. Wrote SYNTHETIC_PROVENANCE.json beside the CSVs.")
    print("!! A lead recovered from these files is the one baked in above.")
    print("!" * 72)


def _row(rng, t, w, sell: bool, big: bool = False):
    amt = float(rng.lognormal(14.0 if big else 11.0, 0.9))
    return dict(
        block_time=t, block_number=_bn(t), tx_hash=_tx(rng), wallet=w,
        event_type="swap",
        token_in="USDC" if sell else "USDT",
        token_out="USDT" if sell else "USDC",
        amount_in=amt, amount_out=amt * float(rng.normal(0.999, 0.002)),
        amount_usd=amt,
    )


def _bn(t):
    return int(16_700_000 + (t - START).total_seconds() // 12)


def _tx(rng):
    return "0x" + "".join(rng.choice(list("0123456789abcdef"), 64))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    make(Path(a.outdir), a.seed)
    _write_provenance(Path(a.outdir), a.seed)



