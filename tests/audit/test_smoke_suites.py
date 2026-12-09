
"""Collect the audit smoke suites as ordinary tests.

The suites live in `geomherd_ext` because they use that layer's fixtures, and
the dependency has to point that way round: the library must not import its own
test tree. This module is the bridge, so `pytest` and `python -m
geomherd_ext.smoke` run exactly the same assertions.

Each case returns an evidence string. That string is the point of the suite --
several cases are findings rather than wiring checks -- so it is surfaced on
failure and available with `-rA`.
"""
from __future__ import annotations

import pytest

from geomherd_ext.smoke import TESTS


def _case_id(fn):
    return fn.__name__[2:] if fn.__name__.startswith("t_") else fn.__name__


@pytest.mark.parametrize("case", TESTS, ids=_case_id)
def test_audit_smoke(case, capsys):
    detail = case()
    with capsys.disabled():
        print(f"    {_case_id(case)}: {detail}")


