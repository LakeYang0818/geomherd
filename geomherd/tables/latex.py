
"""Table builders. Every table is a functional of a panel, never of raw geometry."""
from __future__ import annotations

import pandas as pd


def lead_time_table(per_method: pd.DataFrame, signals=None) -> str:
    d = per_method if signals is None else per_method[per_method.signal.isin(signals)]
    rows = ["\\begin{tabular}{lrrrr}", "\\toprule",
            "Signal & Median lead & Recall & FAR & Score-AUROC \\\\", "\\midrule"]
    for _, r in d.iterrows():
        lead = "--" if pd.isna(r["median_lead"]) else f"{r['median_lead']:.0f}"
        rows.append(f"{r['signal'].replace('_',' ')} & {lead} & {r['recall']:.3f} & "
                    f"{r['far']:.3f} & {r['auroc_score']:.3f} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


def paired_table(paired: pd.DataFrame) -> str:
    rows = ["\\begin{tabular}{lrrrl}", "\\toprule",
            "Baseline & $\\Delta$ median & $n$ & $p_{\\text{Holm}}$ & note \\\\", "\\midrule"]
    for _, r in paired.iterrows():
        note = "resolution-limited" if r.get("resolution_limited") else ""
        rows.append(f"{r['baseline'].replace('_',' ')} & {r['median_diff']:.1f} & "
                    f"{int(r['n_paired'])} & {r['p_holm']:.3f} & {note} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


__all__ = ["lead_time_table", "paired_table"]



