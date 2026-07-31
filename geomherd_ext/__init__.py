"""geomherd_ext -- a read-only evaluation layer over the geomherd repository.

Drop this package next to `geomherd/`. Nothing in here writes into the
manuscript, mutates the repository, or invalidates a cache. It answers one
question per module and exits non-zero when the answer is no.

    orient    which direction is alarming, per signal
    adapter   frozen cache -> oriented Slate
    detect    GLR / CUSUM statistics, matched-FAR thresholds, censored delay
    frontier  the matched false-alarm frontier, paired tests, label audit
    enhance   density-controlled channels and leakage-free fusion
    wo3_gate  the runner: legacy vs improved, side by side, on one cache

Run `python -m geomherd_ext.smoke` first: it needs no cache and no config, so
the wiring is provable before any hours are spent.
"""

__version__ = "0.4.0"

from . import adapter, detect, enhance, frontier, orient  # noqa: F401

__all__ = ["orient", "adapter", "detect", "frontier", "enhance"]
