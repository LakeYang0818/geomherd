"""Audit an existing figure raster for AAAI colour compliance.

Reports, for the dominant ink colours actually present in the image:
  * WCAG 2.0 relative luminance and contrast ratio vs white
  * ITU-R BT.709 greyscale value (what a greyscale printer sees)
  * pairwise greyscale separation (the failure mode AAAI warns about)
"""
import sys
from collections import Counter

import numpy as np
from PIL import Image


def srgb_to_linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rel_luminance(rgb):
    r, g, b = srgb_to_linear(np.asarray(rgb, dtype=float))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(rgb1, rgb2):
    l1, l2 = rel_luminance(rgb1), rel_luminance(rgb2)
    lo, hi = sorted((l1, l2))
    return (hi + 0.05) / (lo + 0.05)


def grey709(rgb):
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def dominant_inks(path, n=8, min_frac=0.0015):
    """Quantise and return the most common non-near-white, non-near-black colours."""
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).reshape(-1, 3).astype(int)
    # drop near-white background and near-black text
    keep = ~((a > 235).all(axis=1) | (a < 45).all(axis=1))
    a = a[keep]
    if len(a) == 0:
        return []
    # drop near-greys (|max-min| small) so we audit the *colour* decisions
    spread = a.max(axis=1) - a.min(axis=1)
    a = a[spread > 25]
    if len(a) == 0:
        return []
    q = (a // 24) * 24 + 12                       # coarse quantisation
    counts = Counter(map(tuple, q))
    total = sum(counts.values())
    out = []
    for col, cnt in counts.most_common(n * 4):
        frac = cnt / total
        if frac < min_frac:
            continue
        out.append((tuple(int(x) for x in col), frac))
        if len(out) >= n:
            break
    return out


def audit(path):
    print("=" * 74)
    print(f"FIGURE: {path}")
    print("=" * 74)
    inks = dominant_inks(path)
    if not inks:
        print("  no saturated ink colours detected (greyscale figure)")
        return
    print(f"{'hex':<9}{'RGB':<16}{'area%':>7}{'contr/white':>13}{'grey0-255':>11}  verdict")
    print("-" * 74)
    rows = []
    for rgb, frac in inks:
        cr = contrast_ratio(rgb, (255, 255, 255))
        g = grey709(rgb)
        hexs = "#%02X%02X%02X" % rgb
        flag = "OK" if cr >= 4.5 else ("WEAK" if cr >= 3.0 else "FAIL <4.5:1")
        print(f"{hexs:<9}{str(rgb):<16}{frac*100:>6.1f}%{cr:>12.2f}:1{g:>11.0f}  {flag}")
        rows.append((hexs, rgb, cr, g))

    print("\nPAIRWISE GREYSCALE SEPARATION (archival greyscale print):")
    print("  rule of thumb: need >= 40/255 separation to stay distinguishable")
    worst = None
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            d = abs(rows[i][3] - rows[j][3])
            status = "OK" if d >= 40 else ("TIGHT" if d >= 25 else "COLLIDES")
            if worst is None or d < worst[0]:
                worst = (d, rows[i][0], rows[j][0])
            if d < 40:
                print(f"  {rows[i][0]} vs {rows[j][0]}: delta_grey={d:5.1f}   -> {status}")
    if worst:
        print(f"\n  worst pair: {worst[1]} vs {worst[2]}  (delta_grey={worst[0]:.1f})")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        audit(p)
        print()

