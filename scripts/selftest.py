#!/usr/bin/env python3
"""Run the test suite without pytest (pytest is used when available)."""
import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    files = sorted(ROOT.glob("tests/**/test_*.py"))
    passed = failed = 0
    failures = []
    for f in files:
        mod_name = f.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".")
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            failed += 1
            failures.append((mod_name, traceback.format_exc()))
            continue
        for name in dir(mod):
            if not name.startswith("test_"):
                continue
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            try:
                fn()
                passed += 1
            except Exception:
                failed += 1
                failures.append((f"{mod_name}.{name}", traceback.format_exc()))
    for name, tb in failures:
        print(f"\nFAIL {name}\n{tb}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

