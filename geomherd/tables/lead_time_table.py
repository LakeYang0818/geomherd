"""Lead-time head-to-head table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def _fmt_lead(median: float) -> str:
    if pd.isna(median):
        return "n/a"
    return f"{median:.0f}"


def _fmt_diff(diff: float, lo: float, hi: float, p: float) -> str:
    if pd.isna(diff):
        return "n/a"
    star = "*" if pd.notna(p) and p < 0.05 else ""
    return f"${diff:+.1f}{star}$ [{lo:+.1f}, {hi:+.1f}]"


def build_lead_time_table(
    per_method: pd.DataFrame,
    paired: pd.DataFrame,
    out_path: str | Path | None = None,
    geomherd_method: str = "geomherd",
) -> str:
    methods = list(per_method["method"].unique())
    if geomherd_method in methods:
        methods = [geomherd_method, *[m for m in methods if m != geomherd_method]]

    rows: list[str] = []
    rows.append(r"\begin{tabular}{lrrrr}")
    rows.append(r"\toprule")
    rows.append(r"Method & Co-fired ($n$) & Med.\ lead & Diff vs.\ GeomHerd & $p$ \\")
    rows.append(r"\midrule")

    for m in methods:
        sub = per_method[per_method["method"] == m]
        if sub.empty:
            continue
        n_co = int(sub["n_co_fired"].sum())
        n_total = int(sub["n_seeds"].sum())
        med = float(sub["median_lead"].mean()) if sub["median_lead"].notna().any() else float("nan")
        if m == geomherd_method:
            diff_cell = "(reference)"
            p_cell = "--"
        else:
            paired_row = paired[paired["baseline"] == m] if "baseline" in paired.columns else paired.iloc[0:0]
            if paired_row.empty:
                diff_cell = "n/a"
                p_cell = "n/a"
            else:
                pr = paired_row.iloc[0]
                diff_cell = _fmt_diff(pr["median_diff"], pr["ci_lo"], pr["ci_hi"], pr["p_value"])
                p_cell = f"{pr['p_value']:.3f}" if pd.notna(pr["p_value"]) else "n/a"
        rows.append(rf"{m} & {n_co}/{n_total} & {_fmt_lead(med)} & {diff_cell} & {p_cell} \\")
    rows.append(r"\bottomrule")
    rows.append(r"\end{tabular}")
    table_tex = "\n".join(rows)
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table_tex + "\n")
    return table_tex
