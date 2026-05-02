"""
triage_existing.py — analyse per_trajectory.csv from the v33b run.

Computes:
  - per-diagnostic FPR on subcritical sweep values (κ/κc < 1)
  - per-diagnostic TPR on supercritical (κ/κc >= 1)
  - paired Δ (kappa_bar − srinivasan2026) and (tau_sing − srinivasan2026)
    on supercritical CWS trajectories where both fire
  - calibration recommendations (which thresholds need to loosen / tighten)

Run:
    python3 triage_existing.py per_trajectory.csv
    python3 triage_existing.py per_trajectory.csv --json-out path/to/triage_summary.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Substrate calibration: which sweep values are subcritical / supercritical.
# CWS:    sweep is κ/κc, so 0.5 subcritical, 1.5 / 2.5 supercritical.
# LLM:    sweep is behavioral_uniformity 0.2 / 0.5 / 0.9; per the v33b config
#         remap, 0.2 is "subcritical" and 0.9 "supercritical". 0.5 is borderline.
# ---------------------------------------------------------------------------
SUB_CRITERION = {
    "cws":       lambda v: float(v) < 1.0,
    "llm_agent": lambda v: float(v) < 0.4,
}
SUP_CRITERION = {
    "cws":       lambda v: float(v) >= 1.0,
    "llm_agent": lambda v: float(v) >= 0.7,
}

DIAG_GROUPS = {
    "geom_agent":  ["geomherd_kappa_bar", "geomherd_tau_sing"],
    "geom_corr":   ["srinivasan2026", "sandhu2016", "gong2023"],
    "agent_other": ["tessera2026"],
    "csad":        ["csad_simple"],
}
ALL_DIAGS = sum(DIAG_GROUPS.values(), [])


def fired(row: pd.Series) -> bool:
    return int(row["alarm_t"]) >= 0


def has_event(row: pd.Series) -> bool:
    return int(row["event_t"]) >= 0


def fpr_tpr_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for substrate, sub_df in df.groupby("substrate"):
        sub_test = SUB_CRITERION[substrate]
        sup_test = SUP_CRITERION[substrate]
        for diag in ALL_DIAGS:
            d = sub_df[sub_df["diag"] == diag]
            n_sub = (d["sweep_value"].apply(sub_test)).sum()
            n_sup = (d["sweep_value"].apply(sup_test)).sum()
            fp = ((d["sweep_value"].apply(sub_test)) & (d["alarm_t"] >= 0)).sum()
            tp = ((d["sweep_value"].apply(sup_test)) & (d["alarm_t"] >= 0)).sum()
            fpr = fp / n_sub if n_sub else float("nan")
            tpr = tp / n_sup if n_sup else float("nan")
            rows.append({
                "substrate": substrate, "diag": diag,
                "n_sub": int(n_sub), "FP": int(fp), "FPR": round(fpr, 3),
                "n_sup": int(n_sup), "TP": int(tp), "TPR": round(tpr, 3),
            })
    return pd.DataFrame(rows)


def lead_supercritical(df: pd.DataFrame) -> pd.DataFrame:
    """Lead time only on supercritical *and* where event fired."""
    rows = []
    for substrate, sub_df in df.groupby("substrate"):
        sup_test = SUP_CRITERION[substrate]
        for diag in ALL_DIAGS:
            d = sub_df[(sub_df["diag"] == diag) &
                       (sub_df["sweep_value"].apply(sup_test)) &
                       (sub_df["event_t"] >= 0) &
                       (sub_df["alarm_t"] >= 0)]
            leads = (d["event_t"] - d["alarm_t"]).astype(float).tolist()
            if leads:
                rows.append({
                    "substrate": substrate, "diag": diag,
                    "n_eligible": int(((sub_df["diag"] == diag) &
                                       (sub_df["sweep_value"].apply(sup_test)) &
                                       (sub_df["event_t"] >= 0)).sum()),
                    "n_detected": len(leads),
                    "median_lead": round(float(np.median(leads)), 1),
                    "min_lead": round(float(np.min(leads)), 1),
                    "max_lead": round(float(np.max(leads)), 1),
                })
            else:
                rows.append({
                    "substrate": substrate, "diag": diag,
                    "n_eligible": int(((sub_df["diag"] == diag) &
                                       (sub_df["sweep_value"].apply(sup_test)) &
                                       (sub_df["event_t"] >= 0)).sum()),
                    "n_detected": 0,
                    "median_lead": float("nan"),
                    "min_lead": float("nan"),
                    "max_lead": float("nan"),
                })
    return pd.DataFrame(rows)


def paired_delta(df: pd.DataFrame, agent_diag: str, corr_diag: str) -> dict:
    """Δ = lead_agent − lead_corr where BOTH fire on the same trajectory."""
    out = {}
    for substrate, sub_df in df.groupby("substrate"):
        sup_test = SUP_CRITERION[substrate]
        # build per-trajectory wide table
        keys = ["sweep_value", "seed"]
        agent = sub_df[sub_df["diag"] == agent_diag].set_index(keys)
        corr  = sub_df[sub_df["diag"] == corr_diag].set_index(keys)
        deltas = []
        for k in agent.index.intersection(corr.index):
            sv = float(k[0]) if not isinstance(k, tuple) else float(k[0])
            if not sup_test(sv):
                continue
            ev = int(agent.loc[k, "event_t"])
            if ev < 0:
                continue
            a = int(agent.loc[k, "alarm_t"])
            c = int(corr.loc[k,  "alarm_t"])
            if a < 0 or c < 0:
                continue
            deltas.append((ev - a) - (ev - c))   # = c - a = lead_agent - lead_corr
        out[substrate] = {
            "agent": agent_diag, "corr": corr_diag,
            "n_paired": len(deltas),
            "median_delta": float(np.median(deltas)) if deltas else float("nan"),
            "values": deltas,
        }
    return out


def calibration_recommendation(fpr_tpr: pd.DataFrame) -> list[str]:
    recs = []
    for _, r in fpr_tpr.iterrows():
        substrate, diag = r["substrate"], r["diag"]
        fpr, tpr, n_sup, n_sub = r["FPR"], r["TPR"], r["n_sup"], r["n_sub"]

        # under-firing: 0 detections supercritical AND 0 false positives.
        # Threshold is too tight; loosen.
        if n_sup and n_sub and tpr == 0.0 and fpr == 0.0:
            recs.append(f"[LOOSEN] {substrate:9s} {diag:24s} "
                        f"FPR=0 TPR=0  → relax k_sigma 3.0→1.5 (or threshold 0.15→0.10)")
        # over-firing: FPR way above target 0.05.
        elif n_sub and not np.isnan(fpr) and fpr > 0.30:
            recs.append(f"[TIGHTEN] {substrate:9s} {diag:24s} "
                        f"FPR={fpr:.2f} (target 0.05) TPR={tpr:.2f} → adaptive threshold needs higher k_sigma or longer warmup")
        # decent but small n_detected: leave but flag
        elif n_sup and tpr > 0 and tpr < 0.5 and not np.isnan(tpr):
            recs.append(f"[WATCH ] {substrate:9s} {diag:24s} "
                        f"FPR={fpr:.2f} TPR={tpr:.2f}  → low power, scale seeds before re-thresholding")
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description="Triage per_trajectory.csv from E1 runs.")
    ap.add_argument("csv", nargs="?", default="per_trajectory.csv")
    ap.add_argument("--json-out", default=None,
                    help="Write triage_summary.json to this path (default: ./triage_summary.json)")
    args = ap.parse_args()
    csv = args.csv
    json_out = args.json_out

    df = pd.read_csv(csv)
    df["sweep_value"] = df["sweep_value"].astype(float)
    df["alarm_t"] = df["alarm_t"].astype(int)
    df["event_t"] = df["event_t"].astype(int)

    print("=" * 72)
    print("FPR / TPR table")
    print("=" * 72)
    ft = fpr_tpr_table(df)
    print(ft.to_string(index=False))

    print()
    print("=" * 72)
    print("Lead-time on supercritical (where event AND alarm fired)")
    print("=" * 72)
    lt = lead_supercritical(df)
    print(lt.to_string(index=False))

    print()
    print("=" * 72)
    print("Paired Δ (lead_agent − lead_corr)")
    print("=" * 72)
    for agent_diag in ("geomherd_kappa_bar", "geomherd_tau_sing"):
        for corr_diag in ("srinivasan2026", "sandhu2016", "gong2023"):
            d = paired_delta(df, agent_diag, corr_diag)
            for sub, info in d.items():
                tag = f"{agent_diag} − {corr_diag}  on {sub}"
                if info["n_paired"] == 0:
                    print(f"  {tag:60s} n_paired=0  (cannot evaluate)")
                else:
                    print(f"  {tag:60s} n_paired={info['n_paired']}  "
                          f"median Δ = {info['median_delta']:.1f}  "
                          f"values = {info['values']}")

    print()
    print("=" * 72)
    print("Calibration recommendations")
    print("=" * 72)
    for line in calibration_recommendation(ft):
        print(" ", line)

    # also dump JSON for downstream
    out = {
        "fpr_tpr": ft.to_dict(orient="records"),
        "lead_supercritical": lt.to_dict(orient="records"),
        "paired_delta": {
            f"{a}__minus__{c}": paired_delta(df, a, c)
            for a in ("geomherd_kappa_bar", "geomherd_tau_sing")
            for c in ("srinivasan2026", "sandhu2016", "gong2023")
        },
    }
    out_path = Path(json_out) if json_out else Path("triage_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print()
    print(f"→ wrote {out_path}")


if __name__ == "__main__":
    main()
