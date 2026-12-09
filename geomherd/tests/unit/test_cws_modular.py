"""Locks on the rb2 substrate options: imitation, seeded modular blocks, local events."""

from __future__ import annotations

import numpy as np

from geomherd.substrates.base import SubstrateOutput
from geomherd.substrates.cws import CwsParams, CwsSimulator

def test_meanfield_default_is_bit_identical_to_the_pre_rb2_model():
    """Compared on THIS machine against a frozen copy of the pre-rb2 simulator.

    A stored hash was the first version of this test, and it failed on another
    platform: float results differ in the last bits across numpy builds. The
    property that matters is that the new code reproduces the old code exactly
    wherever both run, which is what the cached results depend on.
    """
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "_cws_legacy", Path(__file__).with_name("_cws_legacy.py"))
    import sys
    legacy = importlib.util.module_from_spec(spec)
    sys.modules["_cws_legacy"] = legacy      # dataclasses look the module up here
    spec.loader.exec_module(legacy)
    for kr, seed in ((1.8, 3), (0.6, 7)):
        new = CwsSimulator(CwsParams(kappa_ratio=kr, seed=seed)).simulate()
        old = legacy.CwsSimulator(legacy.CwsParams(kappa_ratio=kr, seed=seed)).simulate()
        assert np.array_equal(new.actions, old.actions)
        assert np.array_equal(new.order_parameter, old.order_parameter)
        assert np.array_equal(new.returns, old.returns)
        assert new.block_order is None and new.agent_block is None and new.coupling is None


def test_local_event_kinds():
    bo = np.array([[0.1, 0.1], [0.6, 0.2], [0.6, 0.3], [0.7, 0.6]])
    out = SubstrateOutput(actions=np.zeros((4, 2), int), order_parameter=np.zeros(4),
                          block_order=bo)
    assert out.event_time(0.5, "first_block") == 1
    assert out.event_time(0.5, "spread") == 3
    assert out.event_time(0.5, "global") == -1
    assert SubstrateOutput(actions=np.zeros((4, 2), int),
                           order_parameter=np.zeros(4)).event_time(0.5, "spread") == -1


def test_block_ground_truth_is_emitted():
    o = CwsSimulator(CwsParams(n_noise=24, horizon=60, topology="block", n_blocks=3,
                               p_in=0.6, p_out=0.05, seed=1)).simulate()
    assert o.block_order.shape == (60, 3)
    assert sorted(set(o.agent_block.tolist())) == [0, 1, 2]
    assert o.coupling.shape == (24, 24) and (o.coupling == o.coupling.T).all()


def test_block_kappa_must_match_the_number_of_blocks():
    try:
        CwsSimulator(CwsParams(n_noise=24, horizon=10, topology="block", n_blocks=3,
                               block_kappa=(1.0, 1.0))).simulate()
    except ValueError as e:
        assert "block_kappa" in str(e)
    else:
        raise AssertionError("a block_kappa of the wrong length was accepted")


def _same_block_auroc(q: float) -> float:
    from geomherd.geometry.agent_graph import _agreement_binary
    from geomherd.statistics import auroc_with_bootstrap_ci
    vals = []
    for seed in range(2):
        o = CwsSimulator(CwsParams(n_noise=40, n_fund=4, horizon=600, seed=seed,
                                   topology="block", n_blocks=4, p_in=0.5, p_out=0.02,
                                   kappa_ratio=0.8, imitation_rate=q)).simulate()
        iu = np.triu_indices(40, 1)
        same = (o.agent_block[:, None] == o.agent_block[None, :])[iu].astype(int)
        for t in range(300, 601, 100):
            W = _agreement_binary(o.actions[t - 100:t])
            vals.append(auroc_with_bootstrap_ci(W[iu], same, n_boot=1)["auroc"])
    return float(np.mean(vals))


def test_imitation_makes_the_communities_visible_in_behaviour():
    """Thermal Metropolis moves hide who-copies-whom; direct imitation reveals it."""
    without, with_ = _same_block_auroc(0.0), _same_block_auroc(0.1)
    assert without < 0.6, without
    assert with_ > without + 0.1, (without, with_)


def test_imitation_kernel_sees_who_copied_whom():
    from geomherd.geometry.agent_graph import _agreement_imitation
    rng = np.random.default_rng(0)
    A = rng.integers(1, 9, size=(200, 3))
    A[1:, 1] = A[:-1, 0]          # agent 1 copies agent 0 with a one-step lag
    W = _agreement_imitation(A)
    assert np.allclose(W, W.T)
    assert W[0, 1] > 0.4 and W[0, 2] < 0.2 and W[1, 2] < 0.2
