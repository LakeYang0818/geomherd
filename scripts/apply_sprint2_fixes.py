#!/usr/bin/env python3
"""
apply_sprint2_fixes.py — fix the five errors blocking Sprint 2 + ablations.

Errors fixed (in order they appear in the EC2 log):

  E1: TypeError: MarketClearingConfig.__init__() got an unexpected keyword
      argument 'execution_cost'
      → MAGeomHerd/experiments/E1_lead_time_headtohead.py
        Filter market/cache/llm blocks to known dataclass fields before unpack.

  E2: TypeError: '<' not supported between instances of 'dict' and 'dict'
      at np.quantile(boots, ...)
      → sprint2/03_vicsek/D6_vicsek_lead_time.py
        Replace the bootstrap CI block with the hardened version that coerces
        each AUROC sample to a finite Python float and skips non-coercible
        ones (so np.quantile cannot be handed an object array of dicts).

  E3: UnicodeDecodeError: 'utf-8' codec can't decode byte 0x8b in position 1
      → sprint2/04_realdata/sec_13f_ingest.py
        SEC EDGAR returns gzipped JSON; insert _unwrap_gzip_json_bytes before
        any raw.decode("utf-8") in _discover_filings (and define the helper
        if missing).

  E4: SyntaxError: f-string expression part cannot include a backslash
      → sprint2/05_aggregate/E1b_cross_substrate.py  line ~106
        Extract '\\\\checkmark' / '\\\\xmark' into a variable before the
        f-string. (Python <3.12 doesn't allow backslashes inside f-string
        expressions.)

  E5: Wrong module path in scripts/run_ablations_A02_A10.sh
      → Use ``python -m MAGeomHerd.experiments.E1_lead_time_headtohead``
        (``python -m MAGeomHerd.driver`` has no CLI entrypoint).

Idempotency: each patch is gated by a sentinel comment that, once present,
prevents the patch from re-applying. `--check` reports without modifying;
`--revert` removes patches by their sentinels.

Usage:
    cd /path/to/geom-herd-traders-1
    python scripts/apply_sprint2_fixes.py
    python scripts/apply_sprint2_fixes.py --check
    python scripts/apply_sprint2_fixes.py --revert
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

SENTINELS = {
    "E1": "# >>> sprint2_fix::market_block_filter >>>",
    "E2": "# >>> sprint2_fix::vicsek_boots_hardening >>>",
    "E3": "# >>> sprint2_fix::13f_gzip_unwrap >>>",
    "E4": "# >>> sprint2_fix::e1b_fstring_backslash >>>",
}

# =============================================================================
# E1 — MarketClearingConfig keyword filter
# =============================================================================

E1_PATH = REPO_ROOT / "MAGeomHerd/experiments/E1_lead_time_headtohead.py"
E1_OLD = (
    "        market_block = p_dict.pop(\"market\", {})\n"
    "        cache_block = p_dict.pop(\"cache\", {})\n"
    "        llm_block = p_dict.pop(\"llm\", {})\n"
    "\n"
    "        market_cfg = MarketClearingConfig(**market_block)\n"
    "        cache_cfg = SemanticCacheConfig(**cache_block)\n"
    "        llm_cfg = LLMClientConfig(**llm_block)\n"
)
E1_NEW = f"""        market_block = p_dict.pop("market", {{}})
        cache_block = p_dict.pop("cache", {{}})
        llm_block = p_dict.pop("llm", {{}})

        {SENTINELS['E1']}
        # Filter YAML blocks to fields that the dataclass actually accepts.
        # Without this, an unknown YAML key (e.g. `execution_cost: 0.0005`)
        # raises TypeError. Unknown keys are dropped with a stderr warning so
        # they're visible without breaking the run.
        import dataclasses as _dc, sys as _sys
        def _filter_known(block, cls, name):
            try:
                known = {{f.name for f in _dc.fields(cls)}}
            except TypeError:
                return dict(block)
            unknown = [k for k in block if k not in known]
            if unknown:
                print(f"  [build_abm_for_seed] {{name}}: dropping unknown YAML "
                      f"keys {{unknown}}", file=_sys.stderr)
            return {{k: v for k, v in block.items() if k in known}}
        market_block = _filter_known(market_block, MarketClearingConfig, "market")
        cache_block = _filter_known(cache_block, SemanticCacheConfig, "cache")
        llm_block = _filter_known(llm_block, LLMClientConfig, "llm")
        # <<< sprint2_fix::market_block_filter <<<

        market_cfg = MarketClearingConfig(**market_block)
        cache_cfg = SemanticCacheConfig(**cache_block)
        llm_cfg = LLMClientConfig(**llm_block)
"""

# =============================================================================
# E2 — Vicsek bootstrap-CI hardening
# =============================================================================

E2_PATH = REPO_ROOT / "sprint2/03_vicsek/D6_vicsek_lead_time.py"
E2_PATTERN = re.compile(
    r"    rng\s*=\s*np\.random\.default_rng\(0\)\s*\n"
    r"(?:.*?\n){1,40}?"
    r"    a_lo,\s*a_hi\s*=\s*float\(np\.quantile\(boots,\s*0\.025\)\),\s*"
    r"float\(np\.quantile\(boots,\s*0\.975\)\)\s*\n",
    re.DOTALL,
)
E2_REPLACEMENT = f"""    rng = np.random.default_rng(0)
    {SENTINELS['E2']}
    # Bootstrap CI on AUROC. Each call to _auroc must yield a finite float;
    # we explicitly coerce and skip anything that doesn't to prevent
    # np.quantile from being fed an object array (which fails with
    # 'TypeError: <' not supported between instances of 'dict' and 'dict').
    boots: list = []
    n = len(y)
    if n > 0 and np.isfinite(auroc):
        for _ in range(int(cfg["report"]["bootstrap"]["n_boot"])):
            idx = rng.integers(0, n, size=n)
            yb, sb = y[idx], scores[idx]
            if yb.min() == yb.max():
                continue
            try:
                v = _auroc(yb.astype(float), sb)
            except Exception:
                continue
            try:
                vf = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(vf):
                boots.append(vf)
    boots_arr = np.asarray(boots, dtype=float) if boots else np.empty(0, dtype=float)
    if boots_arr.size > 0:
        a_lo = float(np.quantile(boots_arr, 0.025))
        a_hi = float(np.quantile(boots_arr, 0.975))
    else:
        a_lo, a_hi = float("nan"), float("nan")
    # <<< sprint2_fix::vicsek_boots_hardening <<<
"""

# =============================================================================
# E3 — 13F gzip unwrap before json.loads
# =============================================================================

E3_PATH = REPO_ROOT / "sprint2/04_realdata/sec_13f_ingest.py"

E3_HELPER_NEW = f"""import gzip
import json
{SENTINELS['E3']}_helper

def _unwrap_gzip_json_bytes(body: bytes) -> bytes:
    \"\"\"Strip up to 4 nested gzip wrappers; return original bytes if not gzipped.

    SEC EDGAR can return gzip-encoded responses (Accept-Encoding: gzip in
    headers); urllib does not auto-decompress unlike requests. This helper
    detects the gzip magic 0x1f 0x8b at byte 0 and decompresses; if the body
    is already plain JSON it returns unchanged.
    \"\"\"
    for _ in range(4):
        if len(body) >= 2 and body[:2] == b\"\\x1f\\x8b\":
            body = gzip.decompress(body)
        else:
            break
    return body
# <<< sprint2_fix::13f_gzip_unwrap_helper <<<
"""

E3_DISCOVER_OLD = '    data = json.loads(raw.decode("utf-8"))'
E3_DISCOVER_NEW = (
    f'    {SENTINELS["E3"]}\n'
    f'    raw = _unwrap_gzip_json_bytes(raw)\n'
    f'    # <<< sprint2_fix::13f_gzip_unwrap <<<\n'
    f'    data = json.loads(raw.decode("utf-8"))'
)

# =============================================================================
# E4 — E1b f-string backslash extraction
# =============================================================================

E4_PATH = REPO_ROOT / "sprint2/05_aggregate/E1b_cross_substrate.py"
E4_OLD = (
    "    return f\"{n} & {median_s} & [{lo_s}, {hi_s}] & "
    "{'\\\\\\\\checkmark' if d.get('ci_excludes_zero') else '\\\\\\\\xmark'}\""
)
E4_NEW = (
    f"    {SENTINELS['E4']}\n"
    "    mark = r'\\checkmark' if d.get('ci_excludes_zero') else r'\\xmark'\n"
    "    # <<< sprint2_fix::e1b_fstring_backslash <<<\n"
    "    return f\"{n} & {median_s} & [{lo_s}, {hi_s}] & {mark}\""
)

# =============================================================================
# E5 — wrong module path in run_ablations_A02_A10.sh
# =============================================================================

E5_PATH = REPO_ROOT / "scripts/run_ablations_A02_A10.sh"
E5_OLD = "    if ! python -m MAGeomHerd.driver \\\n"
E5_NEW = "    if ! python -m MAGeomHerd.experiments.E1_lead_time_headtohead \\\n"


def _backup(path: Path) -> Path:
    bak = path.with_suffix(path.suffix + ".sprint2_fix.bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def _patch_replace(path: Path, old: str, new: str, label: str,
                   check_only: bool = False) -> Tuple[bool, str]:
    if not path.exists():
        return False, f"  [{label}] SKIP: {path} not found"
    src = path.read_text()
    if new in src:
        return False, f"  [{label}] OK (already patched)"
    n = src.count(old)
    if n == 0:
        return False, (f"  [{label}] WARN: anchor not found. "
                       f"File may be a different version. Manual review needed.")
    if n > 1:
        return False, (f"  [{label}] WARN: anchor matches {n} times — refusing "
                       f"to patch. Make the anchor unique first.")
    if check_only:
        return True, f"  [{label}] WOULD-PATCH: anchor matches once"
    _backup(path)
    path.write_text(src.replace(old, new))
    return True, f"  [{label}] PATCHED"


def _patch_regex(path: Path, pattern: re.Pattern, replacement: str, label: str,
                 sentinel: str, check_only: bool = False) -> Tuple[bool, str]:
    if not path.exists():
        return False, f"  [{label}] SKIP: {path} not found"
    src = path.read_text()
    if sentinel in src:
        return False, f"  [{label}] OK (already patched)"
    matches = list(pattern.finditer(src))
    if len(matches) == 0:
        return False, (f"  [{label}] WARN: regex anchor not found. "
                       f"Manual review needed.")
    if len(matches) > 1:
        return False, f"  [{label}] WARN: regex anchor matches {len(matches)} times"
    if check_only:
        return True, f"  [{label}] WOULD-PATCH (regex): matches once"
    _backup(path)
    new_src = pattern.sub(replacement, src, count=1)
    path.write_text(new_src)
    return True, f"  [{label}] PATCHED (regex)"


def _patch_e3(check_only: bool = False) -> Tuple[bool, str]:
    path = E3_PATH
    if not path.exists():
        return False, f"  [E3] SKIP: {path} not found"
    src = path.read_text()
    has_helper = "def _unwrap_gzip_json_bytes" in src
    has_unwrap = "_unwrap_gzip_json_bytes(raw)" in src
    if has_helper and has_unwrap:
        return False, "  [E3] OK (already patched)"

    if check_only:
        msgs = []
        if not has_helper:
            msgs.append("would insert _unwrap_gzip_json_bytes helper")
        if E3_DISCOVER_OLD in src and not has_unwrap:
            msgs.append("would patch _discover_filings call site")
        if not msgs:
            return False, "  [E3] no changes needed"
        return True, "  [E3] WOULD-PATCH: " + "; ".join(msgs)

    _backup(path)
    if not has_helper:
        idx = src.find("import json")
        if idx < 0:
            return False, "  [E3] FAIL: could not find import anchor"
        end = src.find("\n", idx) + 1
        insert = E3_HELPER_NEW.replace("import json\n", "", 1)
        src = src[:end] + "\n" + insert + "\n" + src[end:]

    if E3_DISCOVER_OLD in src:
        n = src.count(E3_DISCOVER_OLD)
        if n != 1:
            path.write_text(src)
            return False, (f"  [E3] PARTIAL: helper inserted; call site has "
                           f"{n} matches (need 1). Patch call site manually.")
        src = src.replace(E3_DISCOVER_OLD, E3_DISCOVER_NEW, 1)

    path.write_text(src)
    return True, "  [E3] PATCHED (helper + call site)"


def _revert(path: Path, label: str) -> str:
    bak = path.with_suffix(path.suffix + ".sprint2_fix.bak")
    if bak.exists():
        shutil.copy2(bak, path)
        bak.unlink()
        return f"  [{label}] REVERTED from {bak.name}"
    return f"  [{label}] no backup found; nothing to revert"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="Report what would be changed without modifying files")
    ap.add_argument("--revert", action="store_true",
                    help="Revert from .sprint2_fix.bak files")
    args = ap.parse_args()

    if args.revert:
        print("Reverting Sprint 2 fixes...")
        for path, label in [(E1_PATH, "E1"), (E2_PATH, "E2"), (E3_PATH, "E3"),
                            (E4_PATH, "E4"), (E5_PATH, "E5")]:
            print(_revert(path, label))
        return 0

    os_cwd = Path.cwd()
    if os_cwd.resolve() != REPO_ROOT.resolve():
        print(f"Note: cwd is {os_cwd} but patches target repo {REPO_ROOT}", file=sys.stderr)

    print(f"Sprint 2 fixes — {'CHECK' if args.check else 'APPLY'} mode")
    print(f"Repo root: {REPO_ROOT}")
    print()

    results = []
    if E1_PATH.exists() and SENTINELS["E1"] in E1_PATH.read_text():
        results.append((False, "  [E1] OK (already patched)"))
    else:
        results.append(_patch_replace(E1_PATH, E1_OLD, E1_NEW, "E1", args.check))
    results.append(_patch_regex(E2_PATH, E2_PATTERN, E2_REPLACEMENT, "E2",
                                SENTINELS['E2'], args.check))
    results.append(_patch_e3(args.check))
    results.append(_patch_replace(E4_PATH, E4_OLD, E4_NEW, "E4", args.check))
    if E5_PATH.exists() and E5_OLD not in E5_PATH.read_text() \
            and "MAGeomHerd.experiments.E1_lead_time_headtohead" in E5_PATH.read_text():
        results.append((False, "  [E5] OK (already patched)"))
    else:
        results.append(_patch_replace(E5_PATH, E5_OLD, E5_NEW, "E5", args.check))

    for changed, msg in results:
        print(msg)

    n_changed = sum(1 for c, _ in results if c)
    print()
    print(f"  {n_changed} of 5 patches " +
          ("would be applied" if args.check else "applied/already-OK"))
    print(f"  backups: *.sprint2_fix.bak alongside each patched file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
