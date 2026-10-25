"""Locks on the rb2 pre-registration, its adjudication kinds and pipeline wiring."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
PR = json.loads((ROOT / "prereg" / "rb2.json").read_text())


def test_rb2_prereg_is_consistent_and_its_config_matches():
    import adjudicate_rb1 as adj
    from rebuild_rb1 import design_diff
    assert all(h["kind"] in adj.KINDS for h in PR["hypotheses"])
    assert len({h["id"] for h in PR["hypotheses"]}) == len(PR["hypotheses"])
    for exp, dname in PR["experiments"].items():
        assert design_diff(ROOT / "experiments" / exp / "config.yaml",
                           PR["designs"][dname]) == [], exp
    d = json.loads((ROOT / PR["design_file"]).read_text())
    assert d["qualifying"][0]["n_agents"] == PR["designs"]["contagion"]["substrate.n_agents"]


def test_rb2_kinds_read_probe_and_confirm_outputs():
    import adjudicate_rb1 as adj
    with tempfile.TemporaryDirectory() as t:
        r = Path(t)
        (r / "design_confirm").mkdir()
        (r / "design_confirm" / "design_confirm.json").write_text(json.dumps(
            {"n_seeds": 32, "confirmed": {"recovery_sync": 0.71, "recovery_imit": 0.69,
                                          "spread_rate": 0.41, "runway_ok_rate": 1.0}}))
        (r / "probe").mkdir()
        (r / "probe" / "summary.json").write_text(json.dumps({"identifiability": {
            "meanfield": {"channels": {"kappa_bar": {"r2_on_action_marginal": 0.994,
                                                     "residual_corr_with_block_dispersion": None}}},
            "block": {"channels": {"kappa_bar": {"r2_on_action_marginal": 0.93,
                                                 "residual_corr_with_block_dispersion": -0.25}},
                      "edge_sign": {"base_cross_share": 0.60, "neg_cross_share": 0.71}}}}))
        got = {v["id"]: v["status"] for v in adj.adjudicate(PR, r)}
        assert got["P0"] == "holds" and got["P1"] == "holds"
        assert got["P2"] == "holds" and got["P3"] == "holds"
        assert got["P4"] == "not_available"


def test_config_extra_overrides_any_substrate_field_and_default_is_unchanged():
    from geomherd.pipelines import ExperimentConfig
    from geomherd.pipelines.trajectory import derive_seed, simulate
    from geomherd.substrates.cws import CwsParams, CwsSimulator
    c = ExperimentConfig()
    c.substrate.horizon = 200
    a = simulate(c, 1.8, 3)
    b = CwsSimulator(CwsParams(n_noise=66, n_assets=4, horizon=200, kappa_ratio=1.8,
                               seed=derive_seed(42, 1.8, 3), n_fund=6)).simulate()
    assert np.array_equal(a.actions, b.actions) and np.array_equal(a.returns, b.returns)
    c.substrate.extra = {"n_fund": 2, "topology": "block", "n_blocks": 3}
    o = simulate(c, 0.6, 1)
    assert o.block_order.shape[1] == 3


def test_block_oracle_is_nan_without_communities_and_ordered_with_them():
    from geomherd.pipelines.trajectory import block_oracle_signals
    st = np.array([10, 20])
    nan = block_oracle_signals(None, st)
    assert np.isnan(nan["block_order_max"]).all()
    B = np.tile(np.array([0.2, 0.9, 0.5]), (30, 1))
    o = block_oracle_signals(B, st)
    assert np.allclose(o["block_order_max"], 0.9) and np.allclose(o["block_order_second"], 0.5)
