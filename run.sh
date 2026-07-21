#!/usr/bin/env bash
# Convenience wrapper. QUICK=1 for a fast pass; N_WORKERS to set parallelism.
set -euo pipefail
N_WORKERS="${N_WORKERS:-8}"
QUICK="${QUICK:-0}"
SKIP_TESTS="${SKIP_TESTS:-0}"
RESULTS="${RESULTS:-results}"

[ "$SKIP_TESTS" = "1" ] || python scripts/selftest.py

if [ "$QUICK" = "1" ]; then
  python experiments/E01_lead_time_cws/run.py --smoke --workers "$N_WORKERS" --results "$RESULTS"
  exit 0
fi

python scripts/build_cache.py --workers "$N_WORKERS"
for e in E01_lead_time_cws E12_agent_vs_price_lag E02_lead_time_cws_recall E21_negative_control; do
  echo "=== $e ==="
  python "experiments/$e/run.py" --workers "$N_WORKERS" --results "$RESULTS"
done
python scripts/run_gate.py --results "$RESULTS" --round "run.sh"
