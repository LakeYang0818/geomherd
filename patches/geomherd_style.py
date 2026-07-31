"""AAAI-compliant matplotlib style for GeomHerd figures.

Enforces the AAAI camera-ready figure rules *by construction*:

  1. every semantic colour has >= 4.5:1 contrast on white (WCAG 2.0 AA)
  2. every semantic colour pair is >= 40/255 apart in BT.709 greyscale,
     so the figure survives archival greyscale printing
  3. no information is carried by colour alone -- each series slot ships
     with a hatch, a linestyle and a marker
  4. in-figure text >= 9 pt, line widths >= 0.5 pt
  5. vector PDF output with Type 42 fonts (never Type 3)

Usage
-----
    from geomherd_style import use_aaai_style, SERIES, savefig_aaai

    use_aaai_style()
    fig, ax = plt.subplots(figsize=(3.3, 2.2))   # single column
    s = SERIES[0]
    ax.plot(x, y, color=s.color, linestyle=s.linestyle, marker=s.marker,
            label="GeomHerd")
    savefig_aaai(fig, "fig2a")     # writes fig2a.pdf + fig2a_grey.png

Run this file directly to self-test the palette:
    python geomherd_style.py
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "use_aaai_style",
    "SERIES",
    "INK",
    "GRID",
    "savefig_aaai",
    "contrast_ratio",
    "grey709",
    "verify_palette",
]


# --------------------------------------------------------------------------
# colour science helpers (WCAG 2.0 + BT.709)
# --------------------------------------------------------------------------
def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def relative_luminance(hex_or_rgb) -> float:
    """WCAG 2.0 relative luminance."""
    rgb = _hex_to_rgb(hex_or_rgb) if isinstance(hex_or_rgb, str) else hex_or_rgb
    r, g, b = _srgb_to_linear(np.asarray(rgb, dtype=float))
    return float(0.2126 * r + 0.7152 * g + 0.0722 * b)


def contrast_ratio(a, b="#FFFFFF") -> float:
    """WCAG 2.0 contrast ratio between two colours (default: vs white)."""
    la, lb = relative_luminance(a), relative_luminance(b)
    lo, hi = sorted((la, lb))
    return (hi + 0.05) / (lo + 0.05)


def grey709(hex_or_rgb) -> float:
    """Greyscale value 0-255 a naive greyscale converter/printer produces."""
    r, g, b = _hex_to_rgb(hex_or_rgb) if isinstance(hex_or_rgb, str) else hex_or_rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# --------------------------------------------------------------------------
# the palette
# --------------------------------------------------------------------------
# NOTE ON THE DESIGN CONSTRAINT.
# WCAG >= 4.5:1 on white caps relative luminance at 0.183, which caps the
# BT.709 greyscale value at ~119/255. Every compliant colour therefore lives
# in the greyscale band [0, 119]. At the >= 40/255 separation needed to stay
# readable in greyscale print, that band holds AT MOST THREE series.
#
# This is why the module ships only two strong semantic colours plus ink.
# Any figure needing more than three series must separate them by hatch,
# linestyle, marker or direct labelling -- never by adding more hues.

INK = "#111111"      # primary ink: axes, text, structure
GRID = "#CFCFCF"     # gridlines only -- never carries data
MUTED = "#767676"    # de-emphasised annotation text (4.54:1 on white)


@dataclass(frozen=True)
class SeriesStyle:
    """One series slot: colour + redundant non-colour encodings."""

    color: str
    hatch: str
    linestyle: tuple | str
    marker: str
    name: str

    @property
    def grey(self) -> float:
        return grey709(self.color)

    @property
    def contrast_on_white(self) -> float:
        return contrast_ratio(self.color)


# Slot 0 = "ours" (GeomHerd). Slot 1 = the comparator family.
# Slot 2 = a third series if unavoidable; prefer hatch-only instead.
SERIES: list[SeriesStyle] = [
    SeriesStyle("#08306B", "",     "-",              "o", "primary"),    # dark blue
    SeriesStyle("#A65A00", "///",  (0, (5, 2)),      "s", "comparator"), # dark amber
    SeriesStyle("#000000", "...",  (0, (1, 1.4)),    "^", "control"),    # pure ink
]


def verify_palette(min_contrast: float = 4.5, min_grey_sep: float = 40.0) -> bool:
    """Assert the palette satisfies the AAAI/WCAG constraints. Prints a table."""
    ok = True
    print(f"{'slot':<12}{'hex':<10}{'contrast/white':>15}{'grey':>8}   status")
    print("-" * 58)
    for s in SERIES:
        cr, g = s.contrast_on_white, s.grey
        good = cr >= min_contrast
        ok &= good
        print(
            f"{s.name:<12}{s.color:<10}{cr:>13.2f}:1{g:>8.0f}   "
            f"{'OK' if good else 'FAIL contrast'}"
        )
    print("\npairwise greyscale separation:")
    for a, b in combinations(SERIES, 2):
        d = abs(a.grey - b.grey)
        good = d >= min_grey_sep
        ok &= good
        print(
            f"  {a.name:<11} vs {b.name:<11} delta_grey={d:6.1f}   "
            f"{'OK' if good else 'FAIL -- collides in greyscale'}"
        )
    print(f"\nPALETTE {'PASSES' if ok else 'FAILS'}")
    return ok


# --------------------------------------------------------------------------
# rcParams
# --------------------------------------------------------------------------
# AAAI single column ~3.3 in, double column ~7.0 in. Figures must be sized
# in Python to their final printed width -- never rescaled by
# \includegraphics[width=...] and never cropped with trim/clip.
COLUMN_WIDTH_IN = 3.3
TEXT_WIDTH_IN = 7.0


def use_aaai_style(base_font_pt: float = 9.0) -> None:
    """Install the AAAI-compliant rcParams. Call before creating figures."""
    if base_font_pt < 9.0:
        raise ValueError("AAAI requires >= 9 pt in-figure text")

    mpl.rcParams.update(
        {
            # --- fonts: serif to match the AAAI body text, Type 42 not Type 3
            "font.family": "serif",
            "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,   # TrueType -- NEVER 3
            "ps.fonttype": 42,
            "pdf.compression": 6,
            # --- sizes: 9 pt floor everywhere
            "font.size": base_font_pt,
            "axes.titlesize": base_font_pt,
            "axes.labelsize": base_font_pt,
            "xtick.labelsize": base_font_pt,
            "ytick.labelsize": base_font_pt,
            "legend.fontsize": base_font_pt,
            "figure.titlesize": base_font_pt + 1,
            # --- line widths: 0.5 pt floor, no hairlines
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "lines.markeredgewidth": 0.6,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "grid.linewidth": 0.5,
            "patch.linewidth": 0.6,
            "hatch.linewidth": 0.6,
            # --- structure
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.alpha": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=[s.color for s in SERIES]),
            # --- legend
            "legend.frameon": False,
            "legend.handlelength": 2.4,
            "legend.borderaxespad": 0.3,
            # --- output
            "figure.dpi": 150,
            "savefig.dpi": 400,          # > 300 dpi floor for any raster export
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


# --------------------------------------------------------------------------
# saving + greyscale proof
# --------------------------------------------------------------------------
def savefig_aaai(fig, stem: str, outdir: str = ".", also_png: bool = True) -> list[str]:
    """Save a figure as vector PDF plus an automatic greyscale proof.

    The greyscale proof is the check AAAI's archival-print rule really asks
    for: open ``<stem>_grey.png`` and confirm every series is still
    distinguishable.
    """
    import os

    os.makedirs(outdir, exist_ok=True)
    written = []

    pdf_path = os.path.join(outdir, f"{stem}.pdf")
    fig.savefig(pdf_path)
    written.append(pdf_path)

    if also_png:
        png_path = os.path.join(outdir, f"{stem}.png")
        fig.savefig(png_path, dpi=400)
        written.append(png_path)

        # greyscale proof
        try:
            from PIL import Image

            grey_path = os.path.join(outdir, f"{stem}_grey.png")
            Image.open(png_path).convert("L").save(grey_path)
            written.append(grey_path)
        except ImportError:
            pass

    return written


if __name__ == "__main__":
    print("=" * 58)
    print("GeomHerd AAAI palette self-test")
    print("=" * 58)
    passed = verify_palette()
    print()
    print(f"MUTED annotation grey {MUTED}: "
          f"{contrast_ratio(MUTED):.2f}:1 on white "
          f"({'OK' if contrast_ratio(MUTED) >= 4.5 else 'FAIL'})")
    raise SystemExit(0 if passed else 1)

