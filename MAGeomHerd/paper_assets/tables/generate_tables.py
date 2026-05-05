"""Table generators — booktabs .tex fragments imported by main.tex.

Produces (under paper/tables/):
  tab_lead_time.tex           — §4.1 headline
  tab_diagnostic_health.tex   — App H (Sprint 4 S3)
  tab_ablation_summary.tex    — §5
  tab_appF_veff_bic.tex       — App F (Sprint 3 T2.3)
  tab_appF_cck_regression.tex — App F (Sprint 3 T2.4)
  tab_appF_veff_baselines.tex — App F (Sprint 3 T3.2)

Each table reads the corresponding summary.json. If missing, emits a TBD
placeholder via _common.tbd_placeholder_table.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    REPO_ROOT,
    load_summary, save_table, tbd_placeholder_table, safe_get,
)


def fmt(v, prec=2, default="—"):
    """Pretty-format a float, returning default if v is None or non-finite."""
    if v is None:
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f:  # NaN
        return default
    return f"{f:.{prec}f}"


def _finite_scalar(x) -> bool:
    if x is None:
        return False
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    try:
        f = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def _headline_delta_tuple(hd) -> tuple | None:
    """Parse aggregator ``headline_delta`` → (med, lo, hi, n, REALIZED) or None."""
    if not isinstance(hd, dict) or len(hd) == 0:
        return None
    med = hd.get("median")
    lo = hd.get("ci_lower")
    hi = hd.get("ci_upper")
    n = hd.get("n_paired")
    for x in (med, lo, hi, n):
        if x is None:
            return None
        if isinstance(x, float) and (math.isnan(x) or not math.isfinite(x)):
            return None
    try:
        n_int = int(n)
    except (TypeError, ValueError):
        return None
    if n_int <= 0:
        return None
    return (float(med), float(lo), float(hi), n_int, "REALIZED")


# Display when a substrate / sensitivity cell has no paired estimate (not “unknown work”).
_NA_LEAD_CELLS = (r"\mbox{---}", r"\mbox{---}", r"\mbox{---}", "N/A")


def _cws_row_from_paired_bootstrap() -> tuple | None:
    """Fallback CWS row: Srinivasan comparator from v34d ``paired_bootstrap.json``."""
    p = REPO_ROOT / "MAGeomHerd/results/E1_v34d_cws_binary/paired_bootstrap.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    block = (data.get("cws") or {}).get("srinivasan2026")
    if not isinstance(block, dict):
        return None
    d = block.get("diff")
    lo = block.get("ci_lower")
    hi = block.get("ci_upper")
    n = block.get("n_pairs")
    if not (_finite_scalar(d) and _finite_scalar(lo) and _finite_scalar(hi)
            and _finite_scalar(n)):
        return None
    return (float(d), float(lo), float(hi), int(n), "REALIZED")


def _cross_substrate_lead_pack(cs: dict, key: str) -> tuple | None:
    """Paired headline Δ from cross-substrate JSON, or None if absent / no pairs."""
    blk = cs.get(key)
    if blk is None:
        return None
    return _headline_delta_tuple((blk or {}).get("headline_delta"))


def tab_lead_time():
    """§4.1 — median paired Δ vs correlation-graph headline comparator per substrate.

    Primary: ``MAGeomHerd/results/sprint_2/cross_substrate_summary.json``
    (keys ``CWS``, ``CTZ_v35_path_a``, ``LLM_agent_v35`` → ``headline_delta``).

    CWS fallback: ``paired_bootstrap.json`` (Srinivasan 2026), aligned with
    Table~\\ref{tab:lead-time}. Vicsek (OOD) is not listed here.
    """
    cs_path = REPO_ROOT / "MAGeomHerd/results/sprint_2/cross_substrate_summary.json"
    cs: dict = {}
    if cs_path.exists():
        try:
            cs = json.loads(cs_path.read_text()).get("cross_substrate") or {}
        except json.JSONDecodeError:
            cs = {}

    row_cws = _headline_delta_tuple((cs.get("CWS") or {}).get("headline_delta"))
    if row_cws is None:
        row_cws = _cws_row_from_paired_bootstrap()

    row_ctz = _cross_substrate_lead_pack(cs, "CTZ_v35_path_a")
    row_llm = _cross_substrate_lead_pack(cs, "LLM_agent_v35")

    rows_pack = [
        ("CWS", row_cws),
        ("CTZ", row_ctz),
        ("LLM", row_llm),
    ]

    body_rows = []
    for label, pack in rows_pack:
        if pack is None:
            med_cell, ci, n_cell, st = _NA_LEAD_CELLS
        else:
            med, lo, hi, n, st = pack
            med_cell = fmt(med, prec=0)
            ci = f"[{fmt(lo, prec=0)}, {fmt(hi, prec=0)}]"
            n_cell = fmt(n, prec=0)
        body_rows.append(f"  {label} & {med_cell} & {ci} & {n_cell} & {st} \\\\")
    body = "\n".join(body_rows)

    content = (
        "\\begin{tabular}{lrlcc}\n"
        "  \\toprule\n"
        "  Substrate & median $\\Delta$ & 95\\% CI & $n_\\text{paired}$ & status \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    save_table(content, "tab_lead_time")
    print("  tab_lead_time.tex")


def _s3_metric(by_substrate, substrate_code: str, median_key: str):
    """Sprint 4 S3 writes `by_substrate` as a list of dicts with median_* keys."""
    if not by_substrate:
        return None
    code = substrate_code.upper()
    if isinstance(by_substrate, list):
        for row in by_substrate:
            if str(row.get("substrate", "")).upper() == code:
                return row.get(median_key)
    if isinstance(by_substrate, dict):
        row = by_substrate.get(substrate_code) or by_substrate.get(substrate_code.lower())
        if isinstance(row, dict):
            return row.get(median_key) or row.get(median_key.replace("median_", ""))
    return None


def tab_diagnostic_health():
    """App H — geometry-diagnostic health table (Sprint 4 S3)."""
    summary, status = load_summary("sprint_4", "S3_appH_geom_diag")
    targets = ["> 0.6", "> 0.99", "< 1e-3"]
    labels = [
        r"$\bar\kappa_{OR}$ var contribution",
        r"$V_{eff}$ PSD fraction",
        "mass-flux residual",
    ]
    median_keys = [
        "median_kappa_or_var_contrib",
        "median_veff_psd_frac",
        "median_mass_flux_residual",
    ]

    by_substrate = safe_get(summary, "by_substrate", default=[]) if summary else []

    body_rows = []
    for median_key, target, label in zip(median_keys, targets, labels):
        cws = fmt(_s3_metric(by_substrate, "CWS", median_key), default=r"\textit{TBD}")
        ctz = fmt(_s3_metric(by_substrate, "CTZ", median_key), default=r"\textit{TBD}")
        llm = fmt(_s3_metric(by_substrate, "LLM", median_key), default=r"\textit{TBD}")
        body_rows.append(f"  {label} ({target}) & {cws} & {ctz} & {llm} \\\\")
    body = "\n".join(body_rows)

    content = (
        "\\begin{tabular}{lrrr}\n"
        "  \\toprule\n"
        "  Metric (target) & CWS & CTZ & LLM \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    save_table(content, "tab_diagnostic_health")
    badge = "REALIZED" if status == "realized" else "PSEUDO" if status == "pseudo" else "TBD"
    print(f"  [{badge}] tab_diagnostic_health.tex")


def _repo_path(rel: str) -> Path:
    return REPO_ROOT / rel


def _baseline_cross_substrate_cws(path_rel: str) -> tuple:
    p = _repo_path(path_rel)
    if not p.exists():
        return None, "TBD"
    data = json.loads(p.read_text())
    cs = data.get("cross_substrate") or {}
    hd = None
    for key in ("CWS_v34c", "CWS"):
        blk = cs.get(key)
        if isinstance(blk, dict):
            hd = blk.get("headline_delta")
            if isinstance(hd, dict) and hd.get("median") is not None:
                break
    if not isinstance(hd, dict):
        hd = {}
    med, lo, hi = hd.get("median"), hd.get("ci_lower"), hd.get("ci_upper")
    if not (_finite_scalar(med) and _finite_scalar(lo) and _finite_scalar(hi)):
        return None, "TBD"
    tex = r"$\Delta = %s$ [%s, %s]" % (fmt(med, prec=0), fmt(lo, prec=0), fmt(hi, prec=0))
    return tex, "REALIZED"


def _paired_bootstrap_delta(path_rel: str, substrate: str, comparator: str) -> tuple:
    p = _repo_path(path_rel)
    if not p.exists():
        return None, "TBD"
    data = json.loads(p.read_text())
    block = (data.get(substrate) or {}).get(comparator)
    if not isinstance(block, dict):
        return None, "TBD"
    d, lo, hi = block.get("diff"), block.get("ci_lower"), block.get("ci_upper")
    if not (_finite_scalar(d) and _finite_scalar(lo) and _finite_scalar(hi)):
        return None, "TBD"
    tex = r"$\Delta = %s$ [%s, %s]" % (fmt(d, prec=0), fmt(lo, prec=0), fmt(hi, prec=0))
    return tex, "REALIZED"


def _resolve_t3_5_afr3_summary(path_rel: str) -> Path | None:
    """T3.5 may write under ``MAGeomHerd/results/`` or repo ``results/``."""
    candidates = []
    rel = (path_rel or "").strip()
    if rel:
        candidates.append(_repo_path(rel))
    candidates += [
        REPO_ROOT / "results/sprint_3/T3_5_afr3_vs_orc/summary.json",
        REPO_ROOT / "MAGeomHerd/results/sprint_3/T3_5_afr3_vs_orc/summary.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _t3_5_afr3_correlation(path_rel: str) -> tuple:
    """App F / T3.5: median AFR-3 vs ORC correlation (not headline paired Δ)."""
    p = _resolve_t3_5_afr3_summary(path_rel)
    if p is None:
        return None, "TBD"
    data = json.loads(p.read_text())
    rho = data.get("median_corr_afr3_orc")
    lo, hi = data.get("ci_corr_lo"), data.get("ci_corr_hi")
    if not _finite_scalar(rho):
        return None, "TBD"
    if _finite_scalar(lo) and _finite_scalar(hi):
        tex = r"$\rho_{\mathrm{AFR3,OR}} = %s$ [%s, %s]" % (
            fmt(rho, prec=3), fmt(lo, prec=3), fmt(hi, prec=3))
    else:
        tex = r"$\rho_{\mathrm{AFR3,OR}} = %s$" % fmt(rho, prec=3)
    return tex, "REALIZED"


def _afr3_instead_of_orc_row(paired_path: str, t3_path: str) -> tuple:
    """Prefer paired headline Δ (true ablation bundle); else T3.5 correlation proxy."""
    pp = paired_path.strip()
    if pp:
        tex, st = _paired_bootstrap_delta(pp, "cws", "srinivasan2026")
        if tex is not None:
            return tex, st
    return _t3_5_afr3_correlation(t3_path)


def _s1_tw_delta(path_rel: str, tw: int, ref_tw: int) -> tuple:
    p = _repo_path(path_rel)
    if not p.exists():
        return None, "N/A"
    data = json.loads(p.read_text())
    cells = data.get("by_cell") or []

    def median_for(level: int):
        for c in cells:
            if c.get("param") == "T_w" and c.get("level") == level:
                m = c.get("median_delta")
                return float(m) if _finite_scalar(m) else None
        return None

    m_tw, m_ref = median_for(tw), median_for(ref_tw)
    if m_tw is None or m_ref is None:
        return None, "N/A"
    dd = m_tw - m_ref
    frac = float(data.get("frac_pseudo") or 0)
    st = "PSEUDO" if frac > 1e-6 else "REALIZED"
    tex = r"$\delta\Delta = %+.0f$ (median, vs $T_w=%d$)" % (dd, ref_tw)
    return tex, st


_NA_TABLE = (r"\mbox{---}", "N/A")


def tab_ablation_summary():
    """§5 — reads ``paper_assets/data/tab_ablation_summary_binding.json``."""
    bind_path = Path(__file__).resolve().parents[1] / "data" / "tab_ablation_summary_binding.json"
    body_rows: list[str] = []
    seen_na = False
    seen_pseudo = False

    if not bind_path.exists():
        na_tex, na_st = _NA_TABLE
        rows = [
            ("Path A (continuous spins) [baseline]",  r"$\Delta = 260$ [40, 380]",  "REALIZED"),
            ("Binary edges only",                     na_tex, na_st),
            ("AFR-3 instead of ORC",                  na_tex, na_st),
            (r"$T_w = 80$ (vs 120)",                  na_tex, na_st),
            (r"$T_w = 160$ (vs 120)",                 na_tex, na_st),
        ]
        for label, delta, status in rows:
            body_rows.append(f"  {label} & {delta} & {status} \\\\")
            if status == "N/A":
                seen_na = True
            if status == "PSEUDO":
                seen_pseudo = True
    else:
        bind = json.loads(bind_path.read_text())
        base = bind.get("baseline") or {}
        blabel = base.get("label", "Path A (continuous spins) [baseline]")
        btype = base.get("type", "")
        if btype == "manual":
            btex = base.get("delta_tex")
            bst = base.get("status", "REALIZED")
            if not btex:
                btex, bst = _NA_TABLE
        elif btype == "cross_substrate_cws":
            btex, bst = _baseline_cross_substrate_cws(
                base.get("path", "MAGeomHerd/results/sprint_2/cross_substrate_summary.json"))
        else:
            btex, bst = None, "N/A"
        if btex is None:
            btex, bst = _NA_TABLE
        body_rows.append(f"  {blabel} & {btex} & {bst} \\\\")
        if bst == "N/A":
            seen_na = True
        if bst == "PSEUDO":
            seen_pseudo = True

        na_tex, na_st = _NA_TABLE
        for var in bind.get("variants", []):
            label = var["label"]
            vtype = var.get("type", "")
            tex, st = None, na_st
            if vtype == "paired_bootstrap":
                tex, st = _paired_bootstrap_delta(
                    var["path"], var.get("substrate", "cws"), var.get("comparator", "srinivasan2026"))
            elif vtype == "paired_bootstrap_optional":
                tex, st = _paired_bootstrap_delta(
                    var["path"], var.get("substrate", "cws"), var.get("comparator", "srinivasan2026"))
                if tex is None:
                    tex, st = na_tex, na_st
            elif vtype == "t3_5_afr3_correlation":
                tex, st = _t3_5_afr3_correlation(var.get("path", ""))
            elif vtype == "afr3_row_hybrid":
                tex, st = _afr3_instead_of_orc_row(
                    var.get("paired_bootstrap_path", ""),
                    var.get("t3_5_summary_path", "MAGeomHerd/results/sprint_3/T3_5_afr3_vs_orc/summary.json"),
                )
            elif vtype == "s1_tw_delta":
                tex, st = _s1_tw_delta(var["path"], int(var["tw"]), int(var["ref_tw"]))
            if tex is None:
                tex, st = na_tex, na_st
            body_rows.append(f"  {label} & {tex} & {st} \\\\")
            if st == "N/A":
                seen_na = True
            if st == "PSEUDO":
                seen_pseudo = True

    if seen_na:
        worst_badge = "N_A"
    elif seen_pseudo:
        worst_badge = "PSEUDO"
    else:
        worst_badge = "REALIZED"

    body = "\n".join(body_rows)
    content = (
        "\\begin{tabular}{lrl}\n"
        "  \\toprule\n"
        "  Variant & $\\Delta$ or $\\delta\\Delta$ & status \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    save_table(content, "tab_ablation_summary")
    print(f"  [{worst_badge}] tab_ablation_summary.tex")


def tab_appF_veff_bic():
    """App F — V_eff window-length BIC sweep (Sprint 3 T2.3)."""
    summary, status = load_summary("sprint_3", "T2_3_veff_bic")
    default_windows = [60, 80, 100, 120, 140, 160, 200]
    by_window = []
    if summary:
        by_window = safe_get(summary, "by_window", default=[])

    body_rows = []
    if by_window:
        for row in by_window:
            body_rows.append(
                f"  {row['t_w']} & {fmt(row['median_bic'], prec=1)} & "
                f"[{fmt(row['ci_lo'], prec=1)}, {fmt(row['ci_hi'], prec=1)}] & "
                f"{row['n_seeds']} \\\\"
            )
    else:
        for tw in default_windows:
            body_rows.append(
                f"  {tw} & \\textit{{TBD}} & \\textit{{TBD}} & \\textit{{TBD}} \\\\"
            )
    body = "\n".join(body_rows)
    content = (
        "\\begin{tabular}{rrrr}\n"
        "  \\toprule\n"
        "  $T_w$ & median BIC & 95\\% CI & $n$ \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    save_table(content, "tab_appF_veff_bic")
    badge = "REALIZED" if status == "realized" else "PSEUDO" if status == "pseudo" else "TBD"
    print(f"  [{badge}] tab_appF_veff_bic.tex")


def tab_appF_cck_regression():
    """App F — CCK regression decision rule (Sprint 3 T2.4)."""
    summary, status = load_summary("sprint_3", "T2_4_cck_regression")
    rows = [
        (r"median $\beta_2$",
         fmt(safe_get(summary, "median_beta2"), prec=4) if summary else r"\textit{TBD}"),
        (r"frac.\ seeds sig.\ neg.\ $\beta_2$",
         fmt(safe_get(summary, "frac_seeds_significant_negative"), prec=2) if summary else r"\textit{TBD}"),
        ("decision",
         str(safe_get(summary, "decision", default=r"\textit{TBD}")) if summary else r"\textit{TBD}"),
        ("geom uplift ratio (geom events / CCK events)",
         fmt(safe_get(summary, "geom_uplift_ratio"), prec=2) if summary else r"\textit{TBD}"),
    ]
    body = "\n".join(f"  {label} & {value} \\\\" for label, value in rows)
    content = (
        "\\begin{tabular}{lr}\n"
        "  \\toprule\n"
        "  Metric & Value \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    save_table(content, "tab_appF_cck_regression")
    badge = "REALIZED" if status == "realized" else "PSEUDO" if status == "pseudo" else "TBD"
    print(f"  [{badge}] tab_appF_cck_regression.tex")


def tab_appF_veff_baselines():
    """App F — V_eff vs covariance baselines (Sprint 3 T3.2)."""
    summary, status = load_summary("sprint_3", "T3_2_veff_baselines")
    estimators_meta = [
        ("veff",         r"$V_{eff}$ (this work)"),
        ("realized_cov", "Realized covariance"),
        ("ledoit_wolf",  "Ledoit-Wolf shrinkage"),
        ("oas",          "OAS shrinkage"),
        ("glasso",       "Graphical Lasso (CV)"),
    ]
    by_est = {}
    p_values = {}
    if summary:
        by_est = {row["estimator"]: row["median_mae"]
                  for row in safe_get(summary, "by_estimator", default=[])}
        p_values = safe_get(summary, "p_values", default={})

    body_rows = []
    for est_key, est_label in estimators_meta:
        mae = fmt(by_est.get(est_key), prec=4, default=r"\textit{TBD}")
        if est_key == "veff":
            p = "---"
        else:
            p = fmt(p_values.get(f"veff_better_than_{est_key}"), prec=3,
                    default=r"\textit{TBD}")
        body_rows.append(f"  {est_label} & {mae} & {p} \\\\")
    body = "\n".join(body_rows)
    content = (
        "\\begin{tabular}{lrr}\n"
        "  \\toprule\n"
        "  Estimator & median MAE & $p$ ($V_{eff}$ better) \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    save_table(content, "tab_appF_veff_baselines")
    badge = "REALIZED" if status == "realized" else "PSEUDO" if status == "pseudo" else "TBD"
    print(f"  [{badge}] tab_appF_veff_baselines.tex")


def main() -> int:
    print("Generating tables…")
    tab_lead_time()
    tab_diagnostic_health()
    tab_ablation_summary()
    tab_appF_veff_bic()
    tab_appF_cck_regression()
    tab_appF_veff_baselines()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
