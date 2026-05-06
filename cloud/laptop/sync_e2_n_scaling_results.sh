#!/usr/bin/env bash
# Sync EC2-written E2 N-scaling bundles from S3 into MAGeomHerd/results/.
#
# Run this before ``python scripts/run_n_scaling.py aggregate`` on a laptop
# so summaries reflect cloud outputs (not stale local CSVs).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$CLOUD_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "[sync_e2_n_scaling] S3_BUCKET not set." >&2
  exit 1
fi

if ! command -v aws &>/dev/null; then
  echo "[sync_e2_n_scaling] aws CLI not found (try: export PATH=\"/usr/local/bin:/opt/homebrew/bin:\$PATH\")." >&2
  exit 1
fi

LOCAL_RESULTS="$REPO_ROOT/MAGeomHerd/results"
mkdir -p "$LOCAL_RESULTS"

E2_NAMES=(
  E2_n_scaling_N66 E2_n_scaling_N200 E2_n_scaling_N500
  E2_n_scaling_knn_N66 E2_n_scaling_knn_N200 E2_n_scaling_knn_N500
)

echo "[sync_e2_n_scaling] s3://$S3_BUCKET/results/E2_n_scaling_* → $LOCAL_RESULTS/"

for name in "${E2_NAMES[@]}"; do
  prefix="s3://$S3_BUCKET/results/$name/"
  if aws s3 ls "$prefix" &>/dev/null; then
    mkdir -p "$LOCAL_RESULTS/$name"
    echo "  [sync] $name"
    aws s3 sync "$prefix" "$LOCAL_RESULTS/$name/" \
      --delete \
      --exclude "*._*" \
      --exclude ".DS_Store"
  else
    echo "  [skip] no $prefix"
  fi
done

echo "[sync_e2_n_scaling] ✅ E2 bundles synced."
