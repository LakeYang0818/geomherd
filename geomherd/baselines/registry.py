
"""Declarative comparator registry.

Adding a baseline is one registration and zero pipeline edits. A baseline
returns a *signal trace* on the same snapshot grid as the method; the identical
detector is then applied to every trace, so a lead-time difference cannot be an
artefact of one comparator getting a better-tuned detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class BaselineSpec:
    name: str
    fn: Callable[..., np.ndarray]
    group: str = "price_graph"
    requires: tuple[str, ...] = ()
    direction: str = "up"
    description: str = ""
    reads_actions: bool = False


_REGISTRY: dict[str, BaselineSpec] = {}


def register(spec: BaselineSpec) -> BaselineSpec:
    _REGISTRY[spec.name] = spec
    return spec


def get(name: str) -> BaselineSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown baseline {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list[str]:
    return sorted(_REGISTRY)


def by_group(group: str) -> list[str]:
    return sorted(n for n, s in _REGISTRY.items() if s.group == group)


def runnable(names, have: set[str]) -> list[str]:
    """Baselines whose data requirements are met by this substrate."""
    return [n for n in names if set(get(n).requires) <= have]


PRICE_GRAPH = ("srinivasan", "sandhu", "lap_csad")
#: The submitted implementations, under honest names, for before/after tables.
LEGACY_PRICE_GRAPH = ("orc_corr_mean", "samal_forman", "alg_connectivity")
PAIRED = PRICE_GRAPH + ("csad_cck",)
PROFILE = PAIRED + ("lsv", "jiang", "aa_mi", "scheffer")



