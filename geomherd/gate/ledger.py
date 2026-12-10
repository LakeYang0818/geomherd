
"""The claims ledger and the win rubric.

Claims are data, not prose, so the gate can be evaluated mechanically and the
same rubric applies to every claim.

[CHANGED] Three structural additions, each closing a way the gate could pass a
claim the evidence refuses.

**A claim can name a comparator.** C13 read "curvature beats graph density" and
was graded against a floor of 0.0, so it passed on any AUROC above zero and
never compared anything. A claim that names another quantity now carries it in
`comparator`, and the runner is required to fetch both.

**A claim can be unmeasurable rather than unmet.** A lead computed on a design
with no runway is not a small lead, it is not a lead, and grading it NO_WIN
invites someone to widen the operating point until it passes. `NOT_MEASURABLE`
is blocking in exactly the same way and says why.

**Claims can record findings that are not wins.** The result this project
actually has includes a negative: curvature does not beat the free structural
family at any matched budget. A ledger that can only express wins will keep
tempting its owner to delete that row, so `expect` lets a claim declare the
direction it predicts, and `FINDING` records a measured negative as a delivered
result rather than a failure.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["Claim", "LEDGER", "load_ledger", "grade", "write_scoreboard",
           "gate_passes", "BLOCKING_GRADES"]

#: Grades that fail the gate for a necessary claim. `NOT_MEASURABLE` is here
#: deliberately: a design that cannot answer a question has not answered it.
BLOCKING_GRADES = ("NO_WIN", "NO_RESULT", "NOT_MEASURABLE")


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
    #: The quantity this claim must beat, when it is a comparison rather than a
    #: threshold. The runner fetches it and records it in `comparator_value`.
    comparator: str = ""
    comparator_value: float | None = None
    #: "win" for a claim that must exceed its target, "finding" for a measured
    #: statement that is reported whichever way it lands.
    expect: str = "win"


LEDGER = [
    Claim("C1", "Positive-curvature signal leads the herding event at the recall OP",
          True, "E02", "median_lead", "> 0 with a CI excluding 0, on a design "
          "that clears the runway condition"),
    Claim("C2", "Lead survives at the precision OP", True, "E01", "median_lead",
          "> 0 on a design that clears the runway condition"),
    Claim("C3", "beta-minus gives an early contagion-bridge alarm (long lead) "
          "and, scored in its declared direction, discriminates the "
          "contagion regime", True, "E09", "beta_minus_lead",
          "> 0 with a CI excluding 0"),
    Claim("C4", "Agent alarm precedes the price-graph alarm on the same event",
          True, "E12", "median_lag", "> 0, p < 0.05, on the event-conditioned "
          "paired set"),
    Claim("C5", "Lead exceeds price-graph baselines, Holm-corrected",
          True, "E02", "p_holm", "< 0.05 for at least one baseline"),
    Claim("C6", "Score-based discrimination is well above chance",
          True, "E01", "auroc_score", "> 0.7 with CI excluding 0.5"),
    Claim("C7", "Curvature enters the CCK regression with the predicted sign",
          True, "E07", "gamma3_median", "< 0 in most seeds"),
    Claim("C8", "The curvature signature transfers out-of-domain: sign structure "
          "tracks the order-disorder transition (reported qualitatively, not as "
          "a matched AUROC)", False, "E13", "auroc_score", "directional/qualitative"),
    Claim("C9", "Price-graph baselines cannot run on an action-only substrate, "
          "the capability claim that carries the out-of-domain result",
          True, "E13", "price_baselines_available", "empty"),
    Claim("C10", "Result is robust to design choices", True, "E06", "auroc_score",
          "headline within the ablation spread"),
    Claim("C11", "Curvature conditioning improves forecasting", False, "E15",
          "mae_delta", "RESCOPED: the paper makes no forecasting claim"),
    Claim("C12", "Signal appears in real disclosure data", False, "E17", "lead",
          "asset-blocked"),
    Claim("C13", "Curvature beats graph density (geometry earns its place)",
          True, "E06", "auroc_vs_comparator", "kappa_bar >= density",
          comparator="density"),
    Claim("C14", "Signal vanishes under identity shuffling", True, "E21",
          "passes", "True"),
    # --- added after the WO-6/WO-8 audit -----------------------------------
    Claim("C15", "At a matched false-alarm budget the agent graph beats the "
          "price family on censored delay", True, "WO6", "beats_price",
          "at 3 of 4 budgets"),
    Claim("C16", "Curvature does not beat the free structural statistics of its "
          "own graph at any matched budget", False, "WO6", "beats_struct",
          "recorded whichever way it lands", expect="finding"),
    Claim("C17", "Curvature channels add out-of-fold discrimination over the "
          "free family after family-wise correction", True, "WO8E",
          "n_channels_surviving", ">= 3"),
    Claim("C18", "Every channel re-declared by the mechanism fit is stable "
          "within trajectory", True, "WO6", "min_sign_consistency", ">= 0.90"),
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
    if ci and ci[0] is not None and ci[0] > target_min:
        return "HUGE_WIN"
    return "MILD_WIN" if v > target_min else "NO_WIN"


def grade_vs_comparator(value, comparator_value, margin: float = 0.0) -> str:
    """A comparison claim: the method must exceed the named quantity.

    Separate from `grade` because a comparison has no floor to fall back on, and
    silently reusing a floor of zero is precisely how C13 passed for as long as
    it did.
    """
    if value is None or comparator_value is None:
        return "NO_RESULT"
    try:
        v, c = float(value), float(comparator_value)
    except (TypeError, ValueError):
        return "NO_RESULT"
    if v != v or c != c:
        return "NO_RESULT"
    return "MILD_WIN" if v >= c + margin else "NO_WIN"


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
    """A necessary claim blocks unless it is graded a win or recorded a finding.

    Findings never block. They exist so a measured negative can be carried in
    the ledger instead of being deleted from it.
    """
    fails = [c.cid for c in claims
             if c.necessary and c.expect == "win" and c.grade in BLOCKING_GRADES]
    return (not fails), fails


