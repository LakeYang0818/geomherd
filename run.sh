#!/usr/bin/env bash
# GeomHerd — end-to-end reproduction wrapper.
#
# Runs the ordered pipeline: selftest -> build the trace cache -> the headline
# experiments -> the claim-ledger gate. The cache build is the only expensive
# step; everything after it is a cheap functional of that cache.
set -euo pipefail

usage() {
  cat <<'EOF'
GeomHerd reproduction wrapper.

Usage:
  ./run.sh              full pass: selftest -> cache -> experiments -> gate
  QUICK=1 ./run.sh      fast smoke pass (~3 min), skips the expensive cache build
  ./run.sh -h           show this help

Environment knobs (all optional):
  N_WORKERS=8      parallel workers for the cache build and experiments
  QUICK=0          1 = smoke pass only
  SKIP_TESTS=0     1 = skip scripts/selftest.py
  RESULTS=results  output directory for summaries and the scoreboard
  EXPERIMENTS=...  space-separated experiment directory names to run
  PYTHON=python    interpreter to use
EOF
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  "") : ;;
  *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
esac

# Always run from the repo root, regardless of the caller's working directory.
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
N_WORKERS="${N_WORKERS:-8}"
QUICK="${QUICK:-0}"
SKIP_TESTS="${SKIP_TESTS:-0}"
RESULTS="${RESULTS:-results}"
EXPERIMENTS="${EXPERIMENTS:-E01_lead_time_cws E12_agent_vs_price_lag E02_lead_time_cws_recall E21_negative_control}"

command -v "$PYTHON" >/dev/null 2>&1 || { echo "error: '$PYTHON' not found on PATH" >&2; exit 127; }

echo "GeomHerd  |  python=$PYTHON  workers=$N_WORKERS  results=$RESULTS  quick=$QUICK"

# Report whether the fast transport backend (POT) is available. Never fatal:
# the package falls back to exact SciPy transport when POT is missing.
"$PYTHON" - <<'PY' || true
try:
    from geomherd.geometry import has_pot
    print("POT (fast exact transport):",
          "yes" if has_pot() else "no  ->  SciPy fallback, ~20-50x slower (pip install -e '.[fast]')")
except Exception as exc:
    print(f"note: could not import geomherd ({type(exc).__name__}). "
          "Install it first:  pip install -e .")
PY

if [ "$SKIP_TESTS" != "1" ]; then
  echo "=== selftest ==="
  "$PYTHON" scripts/selftest.py
fi

if [ "$QUICK" = "1" ]; then
  echo "=== QUICK smoke pass (E01, --smoke) ==="
  "$PYTHON" experiments/E01_lead_time_cws/run.py --smoke --workers "$N_WORKERS" --results "$RESULTS"
  echo "smoke pass complete."
  exit 0
fi

echo "=== building the trace cache (the one expensive step; resumable) ==="
"$PYTHON" scripts/build_cache.py --workers "$N_WORKERS"

for e in $EXPERIMENTS; do
  echo "=== experiment: $e ==="
  "$PYTHON" "experiments/$e/run.py" --workers "$N_WORKERS" --results "$RESULTS"
done

echo "=== claim ledger / gate ==="
"$PYTHON" scripts/run_gate.py --results "$RESULTS" --round "run.sh"

echo "done. summaries in ./$RESULTS/"
