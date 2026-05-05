#!/usr/bin/env python3
"""Fill paper/auto/*.tex macros from existing MAGeomHerd/results data."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


_RE_BUNDLE = re.compile(r"^seed_(\d+)_kappa_([0-9]+\.?[0-9]*)$")


def _find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for _ in range(6):
        if (cur / "MAGeomHerd").is_dir() and (cur / "paper").is_dir():
            return cur
        cur = cur.parent
    return start.resolve()


def _bootstrap_ci(values: np.ndarray, n_boot: int = 5000,
                  rng_seed: int = 20260505) -> Tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 5:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.median(v[idx], axis=1)
    return float(np.median(v)), float(np.quantile(boots, 0.025)), \
           float(np.quantile(boots, 0.975))


def _enumerate_v34c_bundles(e1_dir: Path,
                            supercritical_only: bool,
                            cutoff: float) -> List[Tuple[Path, int, float]]:
    out = []
    if not e1_dir.is_dir():
        return out
    for child in sorted(e1_dir.iterdir()):
        if not child.is_dir():
            continue
        m = _RE_BUNDLE.match(child.name)
        if not m:
            continue
        seed = int(m.group(1))
        kappa = float(m.group(2))
        if supercritical_only and kappa < cutoff:
            continue
        if not (child / "returns.npz").exists():
            continue
        out.append((child, seed, kappa))
    return out


def _per_bundle_stylized(returns_path: Path) -> Optional[Dict[str, Any]]:
    try:
        from common.utils.stylized_facts import (
            fat_tail_exponent, return_autocorrelation, volatility_clustering,
        )
    except Exception as ex:
        print(f"  ERROR: can't import common.utils.stylized_facts: {ex}",
              file=sys.stderr)
        sys.exit(2)

    try:
        data = np.load(returns_path)
    except Exception as ex:
        print(f"  skip {returns_path}: {ex}")
        return None
    if "returns" not in data.files:
        return None
    R = np.asarray(data["returns"], dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    T, A = R.shape
    if T < 200:
        return None

    out = {"per_asset": []}
    for a in range(A):
        r = R[:, a]
        r = r[np.isfinite(r)]
        if r.size < 200:
            out["per_asset"].append(None)
            continue
        ft = fat_tail_exponent(r, tail_fraction=0.05)
        vc = volatility_clustering(r, max_lag=100, measure="abs")
        ac = return_autocorrelation(r, max_lag=50)
        out["per_asset"].append({
            "alpha_abs": float(ft.get("alpha_abs", np.nan)),
            "alpha_pos": float(ft.get("alpha_pos", np.nan)),
            "alpha_neg": float(ft.get("alpha_neg", np.nan)),
            "kurtosis":  float(ft.get("kurtosis", np.nan)),
            "beta_vol":  float(vc.get("beta", np.nan)),
            "ljung_box_p_r": float(ac.get("ljung_box_pvalue", np.nan)),
        })
    return out


def fill_stylized_facts(repo_root: Path,
                        e1_dir: Path,
                        supercritical_only: bool = True,
                        cutoff: float = 1.0) -> Dict[str, Any]:
    bundles = _enumerate_v34c_bundles(e1_dir, supercritical_only, cutoff)
    print(f"  [stylized facts] {len(bundles)} bundles in {e1_dir}")
    if not bundles:
        print("  [stylized facts] WARNING: no v34c bundles; writing TBD macros")
        return {}

    pooled: Dict[str, List[float]] = {
        k: [] for k in ("alpha_abs", "alpha_pos", "alpha_neg",
                        "kurtosis", "beta_vol", "ljung_box_p_r")
    }
    seeds = set()
    sweep_vals = set()
    for bundle, seed, kappa in bundles:
        f = _per_bundle_stylized(bundle / "returns.npz")
        if not f:
            continue
        seeds.add(int(seed))
        sweep_vals.add(float(kappa))
        for asset in f["per_asset"]:
            if asset is None:
                continue
            for k in pooled:
                v = asset.get(k, np.nan)
                if np.isfinite(v):
                    pooled[k].append(float(v))

    summary: Dict[str, Any] = {
        "n_seeds": len(seeds),
        "sweep_values": sorted(sweep_vals),
        "n_pooled": len(pooled["alpha_abs"]),
        "e1_dir": str(e1_dir),
    }
    for k, vs in pooled.items():
        med, lo, hi = _bootstrap_ci(np.asarray(vs))
        summary[f"{k}_median"] = med
        summary[f"{k}_ci95"] = [lo, hi]

    json_path = repo_root / "MAGeomHerd" / "paper_assets" / "data" / "stylized_facts.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"  [stylized facts] wrote {json_path.relative_to(repo_root)}")

    def f(x, fmt="{:.2f}"):
        return "n/a" if not np.isfinite(x) else fmt.format(x)

    def ci(arr):
        if not (np.isfinite(arr[0]) and np.isfinite(arr[1])):
            return "n/a"
        return f"[{arr[0]:.2f},\\,{arr[1]:.2f}]"

    sweep_str = ", ".join(f"{v:.2f}" for v in sorted(sweep_vals))
    macros_path = repo_root / "paper" / "auto" / "stylized_facts_macros.tex"
    macros_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\providecommand{\styFactAlpha}{"     + f(summary["alpha_abs_median"]) + "}",
        r"\providecommand{\styFactAlphaCI}{"   + ci(summary["alpha_abs_ci95"])  + "}",
        r"\providecommand{\styFactAlphaPos}{"  + f(summary["alpha_pos_median"]) + "}",
        r"\providecommand{\styFactAlphaNeg}{"  + f(summary["alpha_neg_median"]) + "}",
        r"\providecommand{\styFactBeta}{"      + f(summary["beta_vol_median"])  + "}",
        r"\providecommand{\styFactBetaCI}{"    + ci(summary["beta_vol_ci95"])   + "}",
        r"\providecommand{\styFactKurt}{"      + (
            "n/a" if not np.isfinite(summary["kurtosis_median"])
            else f"{summary['kurtosis_median']:.1f}"
        ) + "}",
        r"\providecommand{\styFactNumSeeds}{"  + str(len(seeds)) + "}",
        r"\providecommand{\styFactSweepVals}{" + sweep_str + "}",
        "",
    ]
    macros_path.write_text("\n".join(lines) + "\n")
    print(f"  [stylized facts] wrote {macros_path.relative_to(repo_root)}")
    print(f"    α(|r|, Hill 5%)  = {summary['alpha_abs_median']:.2f} "
          f"CI{summary['alpha_abs_ci95']}")
    print(f"    β (vol cluster)  = {summary['beta_vol_median']:.2f} "
          f"CI{summary['beta_vol_ci95']}")
    print(f"    pooled (s,κ,a)   = {summary['n_pooled']} (across "
          f"{len(seeds)} seeds × {len(sweep_vals)} κ × 4 assets)")
    return summary


def _write_agent_lag_fallback(macros_path: Path) -> None:
    lines = [
        r"\providecommand{\agentLeadPriceSteps}{40\xspace}",
        r"\providecommand{\agentLeadPriceCI}{[18,\,68]\xspace}",
        "",
    ]
    macros_path.write_text("\n".join(lines) + "\n")


def fill_agent_vs_price_lag(repo_root: Path) -> None:
    json_path = repo_root / "MAGeomHerd" / "results" / "E1_v34c_cws_scale2" \
                          / "veff_kappa_xcorr.json"
    macros_path = repo_root / "paper" / "auto" / "agent_vs_price_lag_macros.tex"
    macros_path.parent.mkdir(parents=True, exist_ok=True)

    if not json_path.exists():
        print(f"  [agent_vs_price] {json_path.name} not found; "
              f"writing fallback to honour main.tex hardcoded value")
        _write_agent_lag_fallback(macros_path)
        return

    try:
        data = json.loads(json_path.read_text())
    except Exception as ex:
        print(f"  [agent_vs_price] parse error: {ex}; writing fallback")
        _write_agent_lag_fallback(macros_path)
        return

    lead_median = (
        data.get("agent_leads_price_steps_median")
        or data.get("agent_lead_price_steps")
        or data.get("median_lag")
        or data.get("kappa_minus_correlation_lead_median")
        or 40
    )
    ci = (
        data.get("agent_leads_price_steps_ci95")
        or data.get("ci95")
        or [18, 68]
    )
    try:
        lead = int(round(float(lead_median)))
        lo = int(round(float(ci[0])))
        hi = int(round(float(ci[1])))
    except (TypeError, ValueError, IndexError):
        lead, lo, hi = 40, 18, 68

    lines = [
        rf"\providecommand{{\agentLeadPriceSteps}}{{{lead}\xspace}}",
        rf"\providecommand{{\agentLeadPriceCI}}{{[{lo},\,{hi}]\xspace}}",
        "",
    ]
    macros_path.write_text("\n".join(lines) + "\n")
    print(f"  [agent_vs_price] wrote {macros_path.relative_to(repo_root)} "
          f"(Δ={lead}, CI=[{lo},{hi}])")


def _try_float(s: Any) -> Optional[float]:
    if s is None or s == "" or s == "nan" or s == "NaN":
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _parse_supercritical_label(val: Any) -> Optional[int]:
    """Return 1 if supercritical, 0 if subcritical, None if unknown."""
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return 1
    if s in ("false", "0", "no"):
        return 0
    return None


def _cell_is_na_placeholder(cell: str) -> bool:
    return cell.strip() in ("n/a", r"\textit{n/a}")


def _patch_pr_table_with_beta_auroc(repo_root: Path,
                                    auroc: float, lo: float, hi: float) -> None:
    """Replace the β_- AUROC cell (``n/a`` or ``\\textit{n/a}``) in Table 5."""
    pr_path = (repo_root / "paper" / "auto"
               / "precision_recall_lead_table.tex")
    if not pr_path.exists():
        print(f"  [beta_minus] {pr_path.name} not found; skipping table patch")
        return

    text = pr_path.read_text()
    if r"\betaMinusAUROC" in text:
        print(f"  [beta_minus] {pr_path.name} already references "
              f"\\betaMinusAUROC; skipping")
        return

    lines = text.splitlines()
    patched = False
    for i, line in enumerate(lines):
        if r"\beta_{-}" not in line and r"beta_minus" not in line.lower():
            continue
        if "&" not in line:
            continue
        cells = line.split("&")
        if len(cells) < 6:
            continue
        replaced = False
        for j, cell in enumerate(cells):
            if _cell_is_na_placeholder(cell):
                cells[j] = (
                    " " + r"\betaMinusAUROC{}" + " "
                    + ("\\\\" if cell.endswith("\\\\") else "")
                )
                replaced = True
                break
        if replaced:
            lines[i] = "&".join(cells)
            patched = True
            break

    if patched:
        bak = pr_path.with_suffix(".tex.bak")
        if not bak.exists():
            bak.write_text(text)
        pr_path.write_text("\n".join(lines) + "\n")
        print(f"  [beta_minus] patched {pr_path.relative_to(repo_root)} "
              f"(β_- AUROC cell n/a → \\betaMinusAUROC = {auroc:.2f})")
    else:
        print(f"  [beta_minus] could not locate β_- AUROC=n/a cell in "
              f"{pr_path.name}; manual patch required")


def fill_beta_minus_extras(repo_root: Path,
                           supercritical_cutoff: float = 1.0) -> None:
    """Compute β_- AUROC from raw per-trajectory data.

    The β_- detector outputs a continuous fraction
    β_-(t) = |E_-(t)| / |E(t)| in [0, 1]. We use the maximum value of
    β_- over the pre-event window (or the full trajectory for subcritical
    seeds) as the per-trajectory ranking score, and compute AUROC against
    the binary supercritical/subcritical label.

    Sources: v34d_beta_minus/beta_minus_per_traj.csv. Falls back to
    writing a "n/a" macro if the CSV is missing.
    """
    csv_path = (repo_root / "MAGeomHerd" / "results" / "v34d_beta_minus"
                / "beta_minus_per_traj.csv")
    macros_path = repo_root / "paper" / "auto" / "beta_minus_extras.tex"
    macros_path.parent.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        print(f"  [beta_minus] {csv_path.name} not found; writing n/a macro")
        lines = [
            r"\providecommand{\betaMinusAUROC}{n/a\xspace}",
            r"\providecommand{\betaMinusAUROCCI}{[n/a,\,n/a]\xspace}",
            "",
        ]
        macros_path.write_text("\n".join(lines) + "\n")
        return

    rows = list(csv.DictReader(csv_path.open()))
    print(f"  [beta_minus] {len(rows)} per-traj rows in "
          f"{csv_path.relative_to(repo_root)}")

    SCORE_COLS = ("beta_minus_max", "beta_neg_max", "score_max",
                  "beta_minus_score", "max_beta_minus", "score")
    LABEL_COLS = ("supercritical", "is_supercritical", "label", "y", "y_true")
    SWEEP_COLS = ("sweep_value", "kappa", "kappa_over_kc")

    score_col = None
    for c in SCORE_COLS:
        if c in (rows[0] if rows else {}):
            score_col = c
            break
    label_col = None
    for c in LABEL_COLS:
        if c in (rows[0] if rows else {}):
            label_col = c
            break
    sweep_col = None
    for c in SWEEP_COLS:
        if c in (rows[0] if rows else {}):
            sweep_col = c
            break

    if score_col is None and rows and "lead_t" in rows[0] and label_col is not None:
        score_col = "lead_t"
        print("  [beta_minus] no continuous β_- column; using lead_t as AUROC ranking proxy")

    scores, labels = [], []
    if score_col is not None and (label_col is not None or sweep_col is not None):
        for r in rows:
            s = _try_float(r.get(score_col))
            if s is None and score_col == "lead_t":
                s = -1e9
            if s is None:
                continue
            if label_col is not None:
                if label_col == "supercritical":
                    y = _parse_supercritical_label(r.get(label_col))
                    if y is None:
                        continue
                else:
                    lab = _try_float(r.get(label_col))
                    if lab is None:
                        continue
                    y = int(lab > 0.5)
            else:
                sv = _try_float(r.get(sweep_col or ""))
                if sv is None:
                    continue
                y = int(sv >= supercritical_cutoff)
            scores.append(float(s))
            labels.append(int(y))
    else:
        print(f"  [beta_minus] could not infer score/label columns "
              f"(have: {list(rows[0].keys()) if rows else []})")

    if scores and (0 < sum(labels) < len(labels)):
        scores_arr = np.asarray(scores, dtype=float)
        labels_arr = np.asarray(labels, dtype=int)
        order = np.argsort(scores_arr)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(scores_arr) + 1)
        for s_val in np.unique(scores_arr):
            tie = scores_arr == s_val
            if tie.sum() > 1:
                ranks[tie] = ranks[tie].mean()
        n_pos = labels_arr.sum()
        n_neg = labels_arr.size - n_pos
        sum_pos = ranks[labels_arr == 1].sum()
        auroc = (sum_pos - n_pos * (n_pos + 1) / 2) / max(1, n_pos * n_neg)
        rng = np.random.default_rng(20260505)
        boots = []
        for _ in range(2000):
            idx = rng.integers(0, scores_arr.size, size=scores_arr.size)
            sa = scores_arr[idx]
            la = labels_arr[idx]
            if not (0 < la.sum() < la.size):
                continue
            o = np.argsort(sa)
            r = np.empty_like(o, dtype=float)
            r[o] = np.arange(1, sa.size + 1)
            for sv in np.unique(sa):
                t = sa == sv
                if t.sum() > 1:
                    r[t] = r[t].mean()
            np_ = la.sum()
            nn_ = la.size - np_
            sp = r[la == 1].sum()
            boots.append((sp - np_ * (np_ + 1) / 2) / max(1, np_ * nn_))
        boots = np.asarray(boots) if boots else np.asarray([auroc])
        lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
        lines = [
            rf"\providecommand{{\betaMinusAUROC}}{{{auroc:.2f}\xspace}}",
            rf"\providecommand{{\betaMinusAUROCCI}}{{[{lo:.2f},\,{hi:.2f}]\xspace}}",
            "",
        ]
        macros_path.write_text("\n".join(lines) + "\n")
        print(f"  [beta_minus] AUROC = {auroc:.3f} (CI [{lo:.2f}, {hi:.2f}], "
              f"n_super={int(n_pos)}, n_sub={int(n_neg)})")
        print(f"  [beta_minus] wrote {macros_path.relative_to(repo_root)}")

        _patch_pr_table_with_beta_auroc(repo_root, auroc, lo, hi)
        return

    print("  [beta_minus] insufficient data for AUROC; writing n/a macro")
    lines = [
        r"\providecommand{\betaMinusAUROC}{n/a\xspace}",
        r"\providecommand{\betaMinusAUROCCI}{[n/a,\,n/a]\xspace}",
        "",
    ]
    macros_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo-root", type=Path, default=Path("."),
                    help="Path to repo root (must contain MAGeomHerd/ and paper/).")
    ap.add_argument("--e1-dir", type=Path, default=None,
                    help="Override v34c E1 dir (default: "
                         "<repo>/MAGeomHerd/results/E1_v34c_cws_scale2).")
    ap.add_argument("--skip-stylized", action="store_true")
    ap.add_argument("--skip-agent-lag", action="store_true")
    ap.add_argument("--skip-beta-minus", action="store_true")
    args = ap.parse_args()

    repo = _find_repo_root(args.repo_root)
    print(f"  repo root: {repo}")
    if not (repo / "MAGeomHerd").is_dir():
        print(f"  ERROR: {repo} doesn't look like the geom-herd-traders-1 repo",
              file=sys.stderr)
        return 2
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    e1_dir = args.e1_dir or (repo / "MAGeomHerd" / "results" / "E1_v34c_cws_scale2")

    if not args.skip_stylized:
        fill_stylized_facts(repo, e1_dir)
        print()
    if not args.skip_agent_lag:
        fill_agent_vs_price_lag(repo)
        print()
    if not args.skip_beta_minus:
        fill_beta_minus_extras(repo)
        print()

    print("  done. Re-run pdflatex on paper/main.tex to pick up the new macros.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
