"""
05_ews_liquidation_auc.py
=========================

Early-warning evaluation against Coinglass liquidation labels.

Reads the feature table from ``04_real_saturation_calibration.py`` and
scores three predictors of **large liquidation in the next 24h**
(``liq_next_24h`` column):

    (a) vol baseline (placeholder using ``neg_edge_fraction``)
    (b) CSAD-style baseline from vocabulary collapse
    (c) curvature-style score from ``mean_kappa`` and ``neg_edge_fraction``

Outputs ROC-AUC, PR-AUC, Brier on a temporal train/test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def read_features(path: str):
    p = Path(path)
    if p.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(p)
    if p.suffix == ".csv":
        import pandas as pd

        return pd.read_csv(p)
    if p.suffix == ".json":
        import pandas as pd

        return pd.read_json(p)
    raise ValueError(f"unknown feature file extension: {p.suffix}")


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    sum_ranks_pos = float(np.sum(ranks[pos]))
    return float(
        (sum_ranks_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    )


def brier(y_true: np.ndarray, prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(np.sum(y_true)), 1)
    ap = 0.0
    for i in range(1, len(recall)):
        ap += (recall[i] - recall[i - 1]) * precision[i]
    return float(ap)


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    thresholds = np.unique(scores)[::-1]
    fpr, tpr = [], []
    p = max(int(np.sum(y_true == 1)), 1)
    n = max(int(np.sum(y_true == 0)), 1)
    for th in thresholds:
        pred = (scores >= th).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        tpr.append(tp / p)
        fpr.append(fp / n)
    return np.asarray(fpr), np.asarray(tpr)


def predictor_vol(df) -> np.ndarray:
    return df["neg_edge_fraction"].to_numpy()


def predictor_csad(df) -> np.ndarray:
    v = df["v_eff"].to_numpy()
    return 1.0 - v / (np.max(v) + 1e-9)


def predictor_curvature(df, alpha: float = 0.7) -> np.ndarray:
    a = -df["mean_kappa"].to_numpy()
    b = df["neg_edge_fraction"].to_numpy()

    def z(x: np.ndarray) -> np.ndarray:
        m, s = float(np.mean(x)), float(np.std(x) + 1e-9)
        return (x - m) / s

    return alpha * z(a) + (1.0 - alpha) * z(b)


def calibrate_alpha(df_train) -> float:
    y = df_train["liq_next_24h"].to_numpy()
    best_alpha, best_auc = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 11):
        s = predictor_curvature(df_train, alpha=float(alpha))
        auc = roc_auc(y, s)
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_alpha = float(alpha)
    return best_alpha


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="results/real_saturation.parquet")
    p.add_argument("--out-json", default="results/ews_auc.json")
    p.add_argument("--fig", default="results/ews_auc.pdf")
    p.add_argument("--split", type=float, default=0.5, help="train fraction (time-ordered)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = read_features(args.features).sort_values("t_unix").reset_index(drop=True)
    n_pos = int(df["liq_next_24h"].sum())
    print(f"rows={len(df)}  positives={n_pos}  base_rate={n_pos / max(len(df), 1):.3f}")
    if n_pos < 10:
        print("[warn] very few positives — AUC will be noisy.")

    cut = int(len(df) * args.split)
    df_tr, df_te = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)

    alpha = calibrate_alpha(df_tr)
    print(f"[calibrate] alpha={alpha:.2f} on first {cut} rows")

    preds: Dict[str, np.ndarray] = {
        "vol_baseline": predictor_vol(df_te),
        "csad_baseline": predictor_csad(df_te),
        "curvature_ews": predictor_curvature(df_te, alpha=alpha),
    }
    y_te = df_te["liq_next_24h"].to_numpy()

    report: Dict[str, Dict[str, float]] = {}
    for name, s in preds.items():
        s_prob = (s - s.min()) / (s.max() - s.min() + 1e-9)
        report[name] = {
            "roc_auc": roc_auc(y_te, s),
            "pr_auc": pr_auc(y_te, s),
            "brier": brier(y_te, s_prob),
        }
    report["meta"] = {
        "n_test": int(len(df_te)),
        "n_pos_test": int(np.sum(y_te == 1)),
        "alpha": alpha,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"[write] {args.out_json}")

    try:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(5.8, 5.0))
        for name, s in preds.items():
            fpr, tpr = roc_curve(y_te, s)
            ax.plot(fpr, tpr, label=f"{name}  (AUC = {report[name]['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title("EWS for cross-token liquidation cascades")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.fig)
        print(f"[write] {args.fig}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] figure failed: {e}")


if __name__ == "__main__":
    main()


