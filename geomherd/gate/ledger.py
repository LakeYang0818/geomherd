"""The claims ledger and the win rubric.

Claims are data, not prose, so the gate can be evaluated mechanically and the
same rubric applies to every claim.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Claim:
    cid: str
    text: str
    necessary: bool
    experiment: str
    metric: str
    target: str = ""
    status: str = "unsupplied"
    value: float | None = None
    grade: str = "NO_RESULT"
    note: str = ""


LEDGER = [
    Claim("C1", "Positive-curvature signal leads the herding event at the recall OP",
          True, "E02", "median_lead", "> 0 with a CI excluding 0"),
    Claim("C2", "Lead survives at the precision OP", True, "E01", "median_lead", "> 0"),
    Claim("C3", "beta-minus gives an early contagion-bridge alarm (long lead) "
          "and, scored on negative-curvature magnitude, discriminates the "
          "contagion regime", True, "E09", "beta_minus_lead",
          "> 0 with a CI excluding 0"),
    Claim("C4", "Agent alarm precedes the price-graph alarm on the same event",
          True, "E12", "median_lag", "> 0, p < 0.05"),
    Claim("C5", "Lead exceeds price-graph baselines, Holm-corrected",
          True, "E02", "p_holm", "< 0.05 for at least one baseline"),
    Claim("C6", "Score-based discrimination is well above chance",
          True, "E01", "auroc_score", "> 0.7 with CI excluding 0.5"),
    Claim("C7", "Curvature enters the CCK regression with the predicted sign",
          True, "E07", "gamma3_median", "< 0 in most seeds"),
    Claim("C8", "The curvature signature transfers out-of-domain: sign structure "
          "tracks the order-disorder transition (reported qualitatively, not as "
          "a matched AUROC)", False, "E13", "auroc_score", "directional/qualitative"),
    Claim("C9", "Price-graph baselines cannot run on an action-only substrate "
          "-- the capability claim that carries the out-of-domain result",
          True, "E13", "price_baselines_available", "empty"),
    Claim("C10", "Result is robust to design choices", True, "E06", "auroc_score",
          "headline within the ablation spread"),
    Claim("C11", "Curvature conditioning improves forecasting", False, "E15", "mae_delta",
          "RESCOPED - see docs/DECISIONS.md"),
    Claim("C12", "Signal appears in real disclosure data", False, "E17", "lead", "asset-blocked"),
    Claim("C13", "Curvature beats graph density (geometry earns its place)",
          True, "E06", "auroc_score", "curvature >= density"),
    Claim("C14", "Signal vanishes under identity shuffling", True, "E21", "passes", "True"),
]


def grade(value, target_min=None, ci=None) -> str:
    """HUGE / MILD / NO_WIN, applied identically to every claim."""
    if value is None:
        return "NO_RESULT"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NO_RESULT"
    if v != v:
        return "NO_RESULT"
    if target_min is None:
        return "MILD_WIN"
    if ci and ci[0] > target_min:
        return "HUGE_WIN"
    return "MILD_WIN" if v > target_min else "NO_WIN"


def load_ledger() -> list[Claim]:
    return [Claim(**asdict(c)) for c in LEDGER]


def write_scoreboard(claims, path="results/scoreboard.jsonl", round_label: str = "") -> Path:
    """Append-only: rounds accumulate so regressions are visible."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"utc": datetime.now(timezone.utc).isoformat(), "round": round_label,
           "claims": [asdict(c) for c in claims]}
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return p


def gate_passes(claims) -> tuple[bool, list[str]]:
    fails = [c.cid for c in claims
             if c.necessary and c.grade in ("NO_WIN", "NO_RESULT")]
    return (not fails), fails




