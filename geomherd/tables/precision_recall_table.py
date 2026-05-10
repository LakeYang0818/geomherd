"""Precision/recall/AUROC summary table by method."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.statistics import auroc_with_bootstrap_ci, wilson_ci


def build_precision_recall_table(
    per_trajectory: pd.DataFrame,
    out_path: str | Path | None = None,
    detector_columns: list[str] | None = None,
    event_col: str = "event_onset_t",
    sweep_col: str = "sweep_value",
    super_value: float | None = None,
) -> str:
    if detector_columns is None:
        detector_columns = [c for c in per_trajectory.columns if c.endswith("_alarm_t")]

    df = per_trajectory.copy()
    if super_value is not None:
        df["is_super"] = (df[sweep_col] >= super_value).astype(int)
    else:
        df["is_super"] = (df[event_col] >= 0).astype(int)

    rows: list[str] = []
    rows.append(r"\begin{tabular}{lrrrr}")
    rows.append(r"\toprule")
    rows.append(r"Method & Recall (TPR) & FAR (FPR) & Precision & AUROC \\")
    rows.append(r"\midrule")

    for col in detector_columns:
        method = col.removesuffix("_alarm_t")
        fired = (df[col] >= 0).astype(int).to_numpy()
        is_super = df["is_super"].to_numpy()
        tp = int(np.sum((fired == 1) & (is_super == 1)))
        fn = int(np.sum((fired == 0) & (is_super == 1)))
        fp = int(np.sum((fired == 1) & (is_super == 0)))
        tn = int(np.sum((fired == 0) & (is_super == 0)))
        recall, _, _ = wilson_ci(tp, tp + fn) if (tp + fn) > 0 else (float("nan"),) * 3
        far = fp / max(1, fp + tn)
        precision = tp / max(1, tp + fp)

        score = -df[col].to_numpy().astype(float)
        score = np.where(score == 1, -np.inf, score)
        auroc_out = auroc_with_bootstrap_ci(is_super, score, n_boot=500)

        rows.append(
            f"{method} & {recall:.3f} & {far:.3f} & {precision:.3f} & "
            f"{auroc_out['auroc']:.3f} "
            f"[{auroc_out['ci_lower']:.3f}, {auroc_out['ci_upper']:.3f}] \\\\"
        )
    rows.append(r"\bottomrule")
    rows.append(r"\end{tabular}")
    tex = "\n".join(rows)
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex + "\n")
    return tex
