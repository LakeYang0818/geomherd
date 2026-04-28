#!/usr/bin/env bash
# GeomHerd — one-line install + sanity check.
#
# Creates .venv, installs runtime deps + editable package, runs smoke tests.
# Idempotent: safe to re-run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# 1. Virtual environment
if [ ! -d ".venv" ]; then
    echo "==> Creating .venv ..."
    python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

# 2. Dependencies
echo "==> Upgrading pip ..."
pip install -q -U pip

echo "==> Installing runtime requirements ..."
pip install -q -r requirements.txt

echo "==> Installing geom_herd as editable ..."
pip install -q -e .

# 3. Sanity check
echo "==> Smoke check: import geom_herd ..."
python -c "import geom_herd; print('  geom_herd', geom_herd.__version__)"

echo "==> Smoke check: pytest tests/test_imports.py tests/test_smoke.py ..."
pytest -q tests/test_imports.py tests/test_smoke.py

echo ""
echo "  All good."
echo "  To activate the env in a new shell:  source .venv/bin/activate"
echo "  Read DEVELOPER_GUIDE.md to run experiments."
