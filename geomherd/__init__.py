"""Forward-looking herding quantification via Ricci flow geometry."""

from importlib.metadata import PackageNotFoundError, version

# When the package is not installed (no dist-info), keep this in sync with
# [project].version in pyproject.toml.
_FALLBACK_VERSION = "1.0.0"

try:
    __version__ = version("geomherd")
except PackageNotFoundError:
    __version__ = _FALLBACK_VERSION

__all__ = ["__version__"]
