#!/usr/bin/env python3
"""Read the rb1 results against the locked pre-registration. No judgement calls.

    python scripts/adjudicate_rb1.py --prereg prereg/rb1.json --results results_rb1

Every hypothesis has a `kind`, and each kind is one small function below. The
output is `verdict.json` and `verdict.md` in the results root: per hypothesis the
status (holds / fails / not_available), whether the declared prediction was met,
and the reading the pre-registration attached to that status in advance. The
reading is copied, not written here, so the paper's framing is fixed by what was
declared before the run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _csv(root: Path, rel: str):
    p = root / rel
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:   # a stage that found nothing to score
        return pd.DataFrame()


def _json(root: Path, rel: str):
    p = root / rel
    return json.loads(p.read_text()) if p.exists() else None


def _best_by_budget(df, signals, metric):
    d = df[df["signal"].isin(signals)]
    return d.groupby("budget")[metric].max()


def kind_frontier_wins(h, pr, root):
    df = _csv(root, h["source"])
    if df is None or df.empty or "signal" not in df:
        return "not_available", {}
    metric = pr["evaluation"]["lead_metric"]
    ours = _best_by_budget(df, pr["families"][h["ours"]], metric)
    theirs = _best_by_budget(df, pr["families"][h["theirs"]], metric)
    b = sorted(set(ours.index) & set(theirs.index))
    wins = [float(ours[x]) > float(theirs[x]) for x in b]
    detail = {"budgets": b, "ours": [float(ours[x]) for x in b],
              "theirs": [float(theirs[x]) for x in b], "wins": int(sum(wins))}
    return ("holds" if sum(wins) >= h["min_budgets"] else "fails"), detail


def kind_oracle(h, pr, root):
    df = _csv(root, h["source"])
    if df is None or df.empty or "signal" not in df:
        return "not_available", {}
    metric = pr["evaluation"]["lead_metric"]
    a = df[df.signal == h["signal"]].set_index("budget")[metric]
    o = df[df.signal == h["oracle"]].set_index("budget")[metric]
    b = sorted(set(a.index) & set(o.index))
    if not b:
        return "not_available", {}
    wins = [float(a[x]) > float(o[x]) for x in b]
    return ("holds" if sum(wins) >= h["min_budgets"] else "fails"), {
        "budgets": b, "signal": [float(a[x]) for x in b],
        "oracle": [float(o[x]) for x in b], "wins": int(sum(wins))}


def kind_sufficiency_survivors(h, pr, root):
    df = _csv(root, h["source"])
    if df is None or len(df) == 0 or "channel" not in df or \
            (len(df) == 1 and df["channel"].iloc[0] == "*"):
        return "not_available", ({"why_not": str(df["why_not"].iloc[0])}
                                 if df is not None and len(df) and "why_not" in df else {})
    surv = df[df["survives"].astype(bool)]["channel"].tolist()
    return ("holds" if len(surv) >= h["min_survivors"] else "fails"), {
        "survivors": surv, "n_tested": int(len(df))}


def kind_null_gap(h, pr, root):
    d = _json(root, h["source"])
    if not d:
        return "not_available", {}
    rows = [r for r in d.get("rows", []) if r.get("null") == h["null"]
            and r.get("signal") == h["signal"]]
    if not rows:
        return "not_available", {}
    r = rows[0]
    gap = float(r["auroc_real"]) - float(r["auroc_null"])
    return ("holds" if gap >= h["min_gap"] else "fails"), {
        "auroc_real": r["auroc_real"], "auroc_null": r["auroc_null"], "gap": gap}


def kind_d1(h, pr, root):
    d = _json(root, h["source"])
    if not d or not d.get("available"):
        return "not_available", {}
    ok = (d["median_within_trajectory_spearman"] >= h["min_spearman"]
          and d["abs_auroc_gap"] <= h["max_abs_auroc_gap"])
    return ("holds" if ok else "fails"), d


def kind_mechanism(h, pr, root):
    d = _json(root, h["source"])
    if not d or not np.isfinite(d.get("slope", np.nan)):
        return "not_available", d or {}
    ok = (np.sign(d["slope"]) == h["expected_sign"]
          and d.get("sign_consistency", 0.0) >= h["min_consistency"])
    return ("holds" if ok else "fails"), d


def kind_ablation_gap(h, pr, root):
    df = _csv(root, h["source"])
    if df is None or df.empty:
        return "not_available", {}
    sel = df[df.signal == h["signal"]].set_index("variant")["auroc_score"]
    if h["variant"] not in sel or h["reference"] not in sel:
        return "not_available", {}
    gap = float(sel[h["variant"]]) - float(sel[h["reference"]])
    return ("holds" if abs(gap) <= h["max_abs_gap"] else "fails"), {"gap": gap}


def kind_pre_event(h, pr, root):
    df = _csv(root, h["source"])
    if df is None or "auroc_pre_event" not in df:
        return "not_available", {}
    s = df.set_index("signal")["auroc_pre_event"]
    if h["signal"] not in s or h["control"] not in s:
        return "not_available", {}
    a, c = float(s[h["signal"]]), float(s[h["control"]])
    return ("holds" if a > c else "fails"), {"signal": a, "control": c}


def kind_assets_scaling(h, pr, root):
    d = _json(root, h["source"])
    if not d:
        return "not_available", {}
    rows = [r for r in d.get("rows", []) if int(r.get("n_assets", -1)) == h["n_assets"]]
    if not rows:
        return "not_available", {}
    m = h["metric"]
    best = lambda names: max((float(r[m]) for r in rows  # noqa: E731
                              if r["signal"] in names and r.get(m) is not None
                              and np.isfinite(float(r[m]))), default=float("nan"))
    a, b = best(h["ours"]), best(h["theirs"])
    if not (np.isfinite(a) and np.isfinite(b)):
        return "not_available", {"ours": a, "theirs": b}
    return ("holds" if a > b else "fails"), {"ours": a, "theirs": b}


# ------------------------------------------------------------- rb2 kinds
def kind_design_confirm(h, pr, root):
    d = _json(root, h["source"])
    if not d:
        return "not_available", {}
    c = d["confirmed"]
    rec = max(c.get("recovery_sync", float("nan")), c.get("recovery_imit", float("nan")))
    lo, hi = h["spread_range"]
    ok = (rec >= h["min_recovery"] and lo <= c["spread_rate"] <= hi
          and c["runway_ok_rate"] >= h["min_runway"])
    return ("holds" if ok else "fails"), {"recovery": rec, "spread_rate": c["spread_rate"],
                                          "runway_ok_rate": c["runway_ok_rate"],
                                          "n_seeds": d.get("n_seeds")}


def _probe_channel(root, h):
    d = _json(root, h["source"])
    if not d:
        return None
    return d.get("identifiability", {})


def kind_r2_gap(h, pr, root):
    ident = _probe_channel(root, h)
    if not ident or "meanfield" not in ident or "block" not in ident:
        return "not_available", {}
    mf = ident["meanfield"]["channels"][h["channel"]]["r2_on_action_marginal"]
    bl = ident["block"]["channels"][h["channel"]]["r2_on_action_marginal"]
    ok = mf >= h["min_meanfield_r2"] and (mf - bl) >= h["min_gap"]
    return ("holds" if ok else "fails"), {"r2_meanfield": mf, "r2_modular": bl, "gap": mf - bl}


def kind_residual_corr(h, pr, root):
    ident = _probe_channel(root, h)
    if not ident or "block" not in ident:
        return "not_available", {}
    r = ident["block"]["channels"][h["channel"]]["residual_corr_with_block_dispersion"]
    if r is None or not np.isfinite(r):
        return "not_available", {}
    return ("holds" if abs(r) >= h["min_abs_corr"] else "fails"), {"corr": r}


def kind_enrichment(h, pr, root):
    ident = _probe_channel(root, h)
    if not ident or "block" not in ident:
        return "not_available", {}
    es = ident["block"].get("edge_sign", {})
    base, neg = es.get("base_cross_share"), es.get("neg_cross_share")
    if not base or neg is None:
        return "not_available", es
    ratio = neg / base
    return ("holds" if ratio >= h["min_ratio"] else "fails"), {**es, "ratio": ratio}


KINDS = {k[5:]: v for k, v in globals().items() if k.startswith("kind_")}


def adjudicate(pr: dict, root: Path) -> list[dict]:
    out = []
    for h in pr["hypotheses"]:
        fn = KINDS.get(h["kind"])
        if fn is None:
            raise SystemExit(f"unknown hypothesis kind {h['kind']!r} in {h['id']}")
        status, detail = fn(h, pr, root)
        pred = h.get("prediction")
        out.append({"id": h["id"], "claim": h["claim"], "status": status,
                    "prediction": pred,
                    "prediction_met": (status == pred) if pred in ("holds", "fails") else None,
                    "reading": h["readings"].get(status, "No result: report the gap, not a guess."),
                    "detail": detail})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", default="prereg/rb1.json")
    ap.add_argument("--results", default="results_rb1")
    a = ap.parse_args(argv)
    pr = json.loads(Path(a.prereg).read_text())
    root = Path(a.results)
    rows = adjudicate(pr, root)
    (root / "verdict.json").write_text(json.dumps(rows, indent=2, default=float))
    lines = [f"# {pr.get('id', 'rb')} verdict", "",
             "Status is computed from the result files against the locked rules; "
             "the reading is copied from the pre-registration.", "",
             "| Hypothesis | Status | Predicted | Reading |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['status']} | {r['prediction']} | {r['reading']} |")
    (root / "verdict.md").write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"{r['id']:4s} {r['status']:13s} predicted {r['prediction']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
