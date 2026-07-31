"""AAAI-compliant figure style for GeomHerd, plus a self-check.

Measured problems in the submitted PDFs (six figures, all failing):
  in-figure text 2.7-4.5 pt   vs AAAI "at least nine-point type"
  line widths 0.07-0.40 pt    vs AAAI "stroke width of all lines at least .5 pt"
  RGB rasters                 vs AAAI "must be CMYK, NOT RGB"
  red/blue and buy/hold/sell encodings collapse under grayscale conversion

Root cause: figures were authored at figsize=(7.0, 6.2) in and then scaled to a
3.28 in column by `width=\\linewidth`, a 0.47x shrink (0.23x for the 0.48-width
subfigures). Everything shrank with it.

Fix: author at the FINAL physical size and never let LaTeX rescale.

    import geomherd_figstyle as gfs
    gfs.use()
    fig, ax = plt.subplots(figsize=gfs.SINGLE)      # or gfs.DOUBLE
    ...
    gfs.save(fig, "figures/fig_money")              # writes .pdf + .png + _gray.png
    gfs.check("figures/fig_money.png")              # prints the compliance verdict

In LaTeX: \\includegraphics{figures/fig_money.pdf}   % no width= at all
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# AAAI two-column geometry: 3.3 in columns, .375 in gutter, 7.0 in text width.
SINGLE = (3.25, 2.1)
SINGLE_TALL = (3.25, 3.0)
DOUBLE = (6.9, 3.2)
HALF = (1.60, 1.35)          # the 0.48\linewidth subfigure slot -- author it at this size

# Every entry is >= 4.5:1 against white (WCAG 2.0) AND spread in luminance so the
# tone ladder survives grayscale. Hue alone cannot do this: WCAG >= 4.5:1 forces
# relative luminance <= 0.18, which compresses the achievable gray range -- so
# pattern redundancy below is not optional.
PALETTE = {
    "ours":      "#08306B",   # navy      12.8:1  luma  43
    "baseline":  "#8C1D24",   # crimson    9.1:1  luma  63
    "control":   "#4D4D4D",   # dark grey  8.5:1  luma  77
    "accent":    "#6B3F00",   # brown      9.0:1  luma  69
    "reference": "#000000",   # black     21.0:1  luma   0
    "chance":    "#595959",   # rule       7.0:1  luma  89
    "grid":      "#CCCCCC",   # grid only, carries no information
}
# Non-colour redundancy. AAAI: "Your paper must be decipherable without using
# colour for distinction."
LINESTYLES = {"ours": "-", "baseline": "--", "control": "-.", "accent": (0, (1, 1))}
MARKERS = {"ours": "o", "baseline": "s", "control": "^", "accent": "D"}
HATCHES = {"ours": "", "baseline": "//", "control": "..", "accent": "xx"}


def use(base: float = 9.0) -> None:
    """9 pt floor everywhere; 0.8 pt line floor (AAAI minimum is 0.5)."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base,
        "axes.titlesize": base + 0.5,
        "axes.labelsize": base,
        "xtick.labelsize": base,
        "ytick.labelsize": base,
        "legend.fontsize": base,
        "figure.titlesize": base + 1.0,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.3,
        "patch.linewidth": 0.8,
        "grid.linewidth": 0.6,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "grid.color": PALETTE["grid"],
        "grid.alpha": 1.0,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "pdf.fonttype": 42,      # TrueType, never Type 3 -- AAAI rejects Type 3
        "ps.fonttype": 42,
        "axes.prop_cycle": mpl.cycler(color=[PALETTE["ours"], PALETTE["baseline"],
                                             PALETTE["control"], PALETTE["accent"]]),
    })


def save(fig, stem: str, gray_check: bool = True) -> dict:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    out = {"pdf": str(stem.with_suffix(".pdf")), "png": str(stem.with_suffix(".png"))}
    if gray_check:
        from PIL import Image
        g = Image.open(stem.with_suffix(".png")).convert("L")
        gp = stem.parent / f"{stem.stem}_gray.png"
        g.save(gp)
        out["gray"] = str(gp)
    return out


# ------------------------------------------------------------------ compliance
def _rel_lum(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(rgb, bg=(255, 255, 255)) -> float:
    a, b = _rel_lum(rgb), _rel_lum(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def check(png_path: str, placed_width_pt: float = 234.0, min_pt: float = 9.0) -> dict:
    """Reproduces the audit that flagged the submitted figures.

    placed_width_pt: the width the figure occupies in the PDF (single column
    ~234 pt, double ~497 pt, half-width subfigure ~117 pt).
    """
    from PIL import Image
    im = Image.open(png_path).convert("RGB")
    a = np.array(im)
    H, W, _ = a.shape
    ppi = W / (placed_width_pt / 72.0)

    g = np.array(im.convert("L"))
    dark = g < 120
    rows = dark.any(axis=1)
    runs, s = [], None
    for i, v in enumerate(rows):
        if v and s is None:
            s = i
        if not v and s is not None:
            runs.append(i - s); s = None
    if s is not None:
        runs.append(len(rows) - s)
    text_runs = [r for r in runs if 2 <= r < 0.15 * H]
    min_ink_pt = min(text_runs) * 72 / ppi if text_runs else float("nan")
    est_font = min_ink_pt / 0.72 if text_runs else float("nan")

    mx, mn = a.max(axis=2).astype(int), a.min(axis=2).astype(int)
    sat = (mx - mn) > 40
    fails = []
    if sat.any():
        q = (a[sat] // 24 * 24)
        uniq, cnt = np.unique(q, axis=0, return_counts=True)
        for i in np.argsort(-cnt)[:6]:
            c = tuple(int(v) for v in uniq[i])
            share = cnt[i] / cnt.sum()
            if share > 0.02 and contrast(c) < 4.5:
                fails.append({"rgb": c, "share": round(float(share), 3),
                              "contrast": round(contrast(c), 2)})

    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    gray_spread = float(np.percentile(lum[sat], 90) - np.percentile(lum[sat], 10)) if sat.any() else 0.0

    rep = {
        "file": png_path, "effective_ppi": round(ppi, 1),
        "smallest_text_pt_estimate": round(float(est_font), 2) if text_runs else None,
        "text_ok_9pt": bool(text_runs and est_font >= min_pt),
        "dpi_ok_300": bool(ppi >= 300),
        "low_contrast_colours": fails,
        "contrast_ok_4.5": not fails,
        "grayscale_spread_p10_p90": round(gray_spread, 1),
        "grayscale_ok": bool(gray_spread >= 40),
    }
    rep["PASS"] = all([rep["text_ok_9pt"], rep["dpi_ok_300"],
                       rep["contrast_ok_4.5"], rep["grayscale_ok"]])
    if not rep["grayscale_ok"]:
        rep["hint"] = ("colours are too close in luminance -- add linestyle/marker/hatch "
                       "redundancy; grayscale separation alone cannot be fixed by hue")
    return rep


if __name__ == "__main__":
    import sys
    import json
    use()
    for p in sys.argv[1:]:
        print(json.dumps(check(p), indent=2))

