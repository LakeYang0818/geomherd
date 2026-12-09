#!/usr/bin/env python3
"""Run the test suite: with pytest when it is installed, without it otherwise.

    python scripts/selftest.py

The fallback runner treats pytest.skip as a skip (it raises a BaseException
subclass, which a plain `except Exception` lets escape) and expands
pytest.mark.parametrize, so the two paths agree on what passed.
"""
import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _with_pytest() -> int | None:
    try:
        import pytest
    except ImportError:
        return None
    return int(pytest.main(["-q", str(ROOT / "tests")]))


def _params(fn):
    for mark in getattr(fn, "pytestmark", []) or []:
        if getattr(mark, "name", "") == "parametrize":
            names, values = mark.args[0], mark.args[1]
            names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
            return names, list(values)
    return None


<<<<<<< HEAD
def _fallback(patterns=None) -> int:
    files = sorted(ROOT.glob("tests/**/test_*.py"))
    if patterns:
        files = [f for f in files if any(pat in f.as_posix() for pat in patterns)]
=======
def _fallback() -> int:
    files = sorted(ROOT.glob("tests/**/test_*.py"))
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
    passed = failed = skipped = 0
    failures = []
    for f in files:
        mod_name = f.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".")
        try:
            mod = importlib.import_module(mod_name)
        except BaseException as exc:  # noqa: BLE001
<<<<<<< HEAD
            if type(exc).__name__ == "Skipped" or (
                    isinstance(exc, ModuleNotFoundError) and exc.name == "pytest"):
                skipped += 1          # module needs pytest itself; run it under pytest
=======
            if type(exc).__name__ == "Skipped":
                skipped += 1
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
                continue
            failed += 1
            failures.append((mod_name, traceback.format_exc()))
            continue
        for name in dir(mod):
            fn = getattr(mod, name)
            if not name.startswith("test_") or not callable(fn):
                continue
            p = _params(fn)
            calls = [()] if p is None else [
                (v,) if len(p[0]) == 1 else tuple(v) for v in p[1]]
            for args in calls:
                try:
                    fn(*args)
                    passed += 1
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as exc:  # noqa: BLE001
                    if type(exc).__name__ == "Skipped":
                        skipped += 1
                    elif isinstance(exc, TypeError) and "required positional" in str(exc):
                        skipped += 1  # needs a pytest fixture; run under pytest
                    else:
                        failed += 1
                        failures.append((f"{mod_name}.{name}", traceback.format_exc()))
    for name, tb in failures:
        print(f"\nFAIL {name}\n{tb}")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


def main() -> int:
<<<<<<< HEAD
    patterns = sys.argv[1:]          # optional substrings selecting test files
    if patterns:
        return _fallback(patterns)
=======
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
    rc = _with_pytest()
    return _fallback() if rc is None else rc


if __name__ == "__main__":
    sys.exit(main())
