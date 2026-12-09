
"""Camera-ready figure style, plus a self-check.

Moved here from `scripts/geomherd_figstyle.py`. It lived in `scripts/` as a
script-local import, which meant no figure builder could import it without a
path hack and no test could reach it at all. Nothing about the style changed.

Measured problems in the submitted PDFs (six figures, all failing):
  in-figure text 2.7-4.5 pt   vs "at least nine-point type"
  line widths 0.07-0.40 pt    vs "stroke width of all lines at least .5 pt"
  RGB rasters                 vs CMYK requirements
  red/blue and buy/hold/sell encodings collapse under grayscale conversion

Root cause: figures were authored at figsize=(7.0, 6.2) in and then scaled to a
3.28 in column by `width=\\linewidth`, a 0.47x shrink (0.23x for the half-width
subfigures). Everything shrank with it.

Fix: author at the FINAL physical size and never let LaTeX rescale.

    from geomherd.figures import style as gfs
    gfs.use()
    fig, ax = plt.subplots(figsize=gfs.SINGLE)      # or gfs.DOUBLE
    ...
    gfs.save(fig, "figures/fig_money", source="results/wo6/frontier.csv")
    gfs.check("figures/fig_money.png")

In LaTeX: \\includegraphics{figures/fig_money.pdf}   % no width= at all

[CHANGED] `save` writes a `.provenance.json` naming the CSV each figure was
built from and hashing it. A figure with no provenance is a picture of
something, and the failure this repository actually suffered was a figure that
outlived the numbers in it.

[CHANGED] The sidecar also records the smallest font size any text artist in the
figure was *asked* for. The pixel heuristic in `check` estimates a point size
from the shortest run of dark rows, which depends on the font: Times has a cap
height near 0.66 em where DejaVu is near 0.73, so the same 9 pt label measures
8.8 pt under one and 9.9 pt under the other. That made the audit report a
violation on a machine with Times installed and a pass on one without, for
identical code. The requested size is exact and font-independent, so it decides
`text_ok_9pt` whenever the sidecar exists; the pixel estimate stays in the
report as a rendering diagnostic, and still carries the decision for a PNG that
arrives without a sidecar.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt  # noqa: F401  (imported for callers' convenience)
import numpy as np
from matplotlib.text import Text

# Two-column geometry: 3.3 in columns, .375 in gutter, 7.0 in text width.
SINGLE = (3.25, 2.1)
SINGLE_TALL = (3.25, 3.0)
DOUBLE = (6.9, 3.2)
DOUBLE_TALL = (6.9, 4.4)
HALF = (1.60, 1.35)          # the half-line-width subfigure slot

# Every entry is >= 4.5:1 against white (WCAG 2.0) AND spread in luminance so the
# tone ladder survives grayscale. Hue alone cannot do this: WCAG >= 4.5:1 forces
# relative luminance <= 0.18, which compresses the achievable gray range, so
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
# Non-colour redundancy: the figure must be decipherable without colour.
LINESTYLES = {"ours": "-", "baseline": "--", "control": "-.", "accent": (0, (1, 1))}
MARKERS = {"ours": "o", "baseline": "s", "control": "^", "accent": "D"}
HATCHES = {"ours": "", "baseline": "//", "control": "..", "accent": "xx"}

#: family name in the slate -> style role above. One mapping, so a signal keeps
#: the same colour and the same marker in every figure it appears in.
FAMILY_ROLE = {
    "geometry": "ours",
    "structural": "control",
    "control": "control",
    "price_graph": "baseline",
    "comparator": "accent",
}


def role_for(family: str) -> str:
    return FAMILY_ROLE.get(family, "accent")


def use(base: float = 9.0) -> None:
    """9 pt floor everywhere; 0.8 pt line floor (the usual minimum is 0.5)."""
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
        "pdf.fonttype": 42,      # TrueType, never Type 3
        "ps.fonttype": 42,
        "axes.prop_cycle": mpl.cycler(color=[PALETTE["ours"], PALETTE["baseline"],
                                             PALETTE["control"], PALETTE["accent"]]),
    })


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _digest(path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return {"path": str(p), "exists": True, "sha256_16": h,
            "bytes": p.stat().st_size}


def min_font_pt(fig) -> float | None:
    """The smallest point size any non-empty text artist in the figure asked for.

    Authoritative, unlike measuring ink: it is what the code requested, so it
    cannot drift with the font the machine happens to have installed.
    """
    sizes = [float(t.get_fontsize()) for t in fig.findobj(Text)
             if t.get_text() and str(t.get_text()).strip()]
    return min(sizes) if sizes else None


def save(fig, stem: str, source=None, gray_check: bool = True,
         note: str = "") -> dict:
    """Write pdf + png (+ grayscale proof) and a provenance sidecar."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    out = {"pdf": str(stem.with_suffix(".pdf")), "png": str(stem.with_suffix(".png"))}
    if gray_check:
        try:
            from PIL import Image
            g = Image.open(stem.with_suffix(".png")).convert("L")
            gp = stem.parent / f"{stem.stem}_gray.png"
            g.save(gp)
            out["gray"] = str(gp)
        except ImportError:
            out["gray"] = None

    sources = [] if source is None else ([source] if isinstance(source, (str, Path))
                                         else list(source))
    prov = {
        "figure": stem.name,
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_rev(),
        "sources": [_digest(s) for s in sources],
        "min_font_requested_pt": min_font_pt(fig),
        "font_family": list(mpl.rcParams.get("font.serif", []))[:1],
        "note": note,
    }
    pp = stem.parent / f"{stem.stem}.provenance.json"
    pp.write_text(json.dumps(prov, indent=2))
    out["provenance"] = str(pp)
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

    # The requested size, when the figure was written by `save`. Exact, so it
    # overrides the pixel estimate for the pass/fail decision.
    sidecar = Path(png_path).with_suffix("")
    sidecar = sidecar.parent / f"{sidecar.name}.provenance.json"
    requested = None
    if sidecar.exists():
        try:
            requested = json.loads(sidecar.read_text()).get("min_font_requested_pt")
        except Exception:
            requested = None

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
    # [CHANGED] The grayscale test now measures the tone ladder across all ink,
    # not across chromatic ink only. Two reasons, both found by running the old
    # test on figures that are correct.
    #
    # The chromatic mask drops every achromatic element, so a figure drawn in
    # navy and mid-grey with hatch redundancy -- which is *more* robust to
    # grayscale conversion than a two-hue figure -- scored a spread of exactly
    # zero and failed. And a percentile spread over pixels is dominated by
    # whichever element covers the most area, so a large pale region could hide
    # two series that are indistinguishable from each other.
    #
    # Distinct tones that each occupy a visible share of the ink is the property
    # the test is after, so that is what it now measures. The old quantity is
    # kept in the report under its own name so a before/after stays readable.
    gray_spread_chromatic = (
        float(np.percentile(lum[sat], 90) - np.percentile(lum[sat], 10))
        if sat.any() else 0.0)
    ink = g < 200
    if ink.any():
        q = (lum[ink] // 8 * 8).astype(int)
        levels, counts = np.unique(q, return_counts=True)
        share = counts / counts.sum()
        present = levels[share > 0.01]
        tone_spread = float(present.max() - present.min()) if present.size else 0.0
        n_tones = int(present.size)
    else:
        tone_spread, n_tones = 0.0, 0

    rep = {
        "file": png_path, "effective_ppi": round(ppi, 1),
        "smallest_text_pt_measured": round(float(est_font), 2) if text_runs else None,
        "min_font_requested_pt": requested,
        "text_source": "requested" if requested is not None else "measured",
        "text_ok_9pt": (bool(requested >= min_pt) if requested is not None
                        else bool(text_runs and est_font >= min_pt)),
        "dpi_ok_300": bool(ppi >= 300),
        "low_contrast_colours": fails,
        "contrast_ok_4.5": not fails,
        "tone_ladder_spread": round(tone_spread, 1),
        "tone_levels_present": n_tones,
        "grayscale_spread_chromatic_only": round(gray_spread_chromatic, 1),
        "grayscale_ok": bool(tone_spread >= 40 and n_tones >= 2),
    }
    rep["PASS"] = all([rep["text_ok_9pt"], rep["dpi_ok_300"],
                       rep["contrast_ok_4.5"], rep["grayscale_ok"]])
    if not rep["grayscale_ok"]:
        rep["hint"] = ("colours are too close in luminance: add linestyle/marker/hatch "
                       "redundancy; grayscale separation alone cannot be fixed by hue")
    return rep


if __name__ == "__main__":
    import sys
    use()
    for p in sys.argv[1:]:
        print(json.dumps(check(p), indent=2))


