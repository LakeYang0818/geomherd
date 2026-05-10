#!/usr/bin/env bash
# run_rebuttal_pack.sh — top-level entry that runs heavy + verify in sequence.
# Use on EC2 only. For local dev, use run_local_smoke.sh.

set -euo pipefail
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${THIS_DIR}/run_ec2_heavy.sh"
bash "${THIS_DIR}/verify_full_pack.sh"
