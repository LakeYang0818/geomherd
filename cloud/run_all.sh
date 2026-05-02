#!/usr/bin/env bash
# run_all.sh — laptop-side convenience: setup (idempotent) + sync + launch.
# Equivalent to running 1, 2, 3 in sequence. Does NOT auto-monitor or pull —
# run 4_monitor.sh and 5_pull_results.sh manually after.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/laptop/1_setup_aws.sh"
echo
bash "$SCRIPT_DIR/laptop/2_sync_to_cloud.sh"
echo
bash "$SCRIPT_DIR/laptop/3_launch.sh"
echo
echo "Now run:  bash cloud/laptop/4_monitor.sh"
