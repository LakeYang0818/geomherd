"""Tests for geomherd.tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.tables import build_lead_time_table, build_precision_recall_table


def _per_method_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"method": "geomherd", "sweep_value": 1.5, "n_seeds": 80,
         "n_fired": 60, "n_co_fired": 50, "median_lead": 178.0,
         "fire_rate": 0.75, "fire_ci_lo": 0.65, "fire_ci_hi": 0.83},
        {"method": "sandhu", "sweep_value": 1.5, "n_seeds": 80,
         "n_fired": 50, "n_co_fired": 50, "median_lead": 100.0,
         "fire_rate": 0.62, "fire_ci_lo": 0.51, "fire_ci_hi": 0.72},
    ])


def _paired_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"baseline": "sandhu", "n_pairs": 50, "median_diff": 78.0,
         "ci_lo": 50.0, "ci_hi": 110.0, "p_value": 0.001},
    ])


class TestLeadTimeTable:
    def test_returns_string(self, tmp_path: Path) -> None:
        out = tmp_path / "table.tex"
        tex = build_lead_time_table(_per_method_fixture(), _paired_fixture(), out)
        assert "geomherd" in tex
        assert "sandhu" in tex
        assert out.exists()

    def test_includes_significance_marker(self) -> None:
        tex = build_lead_time_table(_per_method_fixture(), _paired_fixture())
        assert "+78.0*" in tex

    def test_no_paired_baseline(self) -> None:
        tex = build_lead_time_table(_per_method_fixture(), pd.DataFrame())
        assert "n/a" in tex


class TestPrecisionRecallTable:
    def test_returns_string(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(0)
        n = 100
        sweep_values = rng.choice([0.6, 1.5], size=n)
        event = np.where(sweep_values >= 1.0,
                         rng.integers(100, 200, size=n), -1)
        gh_alarm = np.where(sweep_values >= 1.0,
                            event - rng.integers(50, 150, size=n), -1)
        sandhu_alarm = np.where(sweep_values >= 1.0,
                                event - rng.integers(20, 80, size=n), -1)
        df = pd.DataFrame({
            "sweep_value": sweep_values,
            "event_onset_t": event,
            "geomherd_alarm_t": gh_alarm,
            "sandhu_alarm_t": sandhu_alarm,
        })
        out = tmp_path / "pr.tex"
        tex = build_precision_recall_table(df, out, super_value=1.0)
        assert "geomherd" in tex
        assert "sandhu" in tex
        assert out.exists()
