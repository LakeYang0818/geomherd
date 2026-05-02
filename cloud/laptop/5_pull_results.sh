#!/usr/bin/env bash
# 5_pull_results.sh — sync sprint 2 + sprint 4 results from S3 back to local.
#
# Pulls into MAGeomHerd/results/sprint_{2,4}/ and the cloud-side logs into
# MAGeomHerd/results/cloud_logs/. The Sprint 1.5c and Sprint 3 dirs are not
# touched (cloud doesn't write them).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$CLOUD_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "[5_pull] S3_BUCKET not set." >&2
  exit 1
fi

LOCAL_RESULTS="$REPO_ROOT/MAGeomHerd/results"
mkdir -p "$LOCAL_RESULTS/sprint_2" "$LOCAL_RESULTS/sprint_4" "$LOCAL_RESULTS/cloud_logs"

echo "[5_pull] s3://$S3_BUCKET/results/  →  $LOCAL_RESULTS/"

# Sprint 2 + Sprint 4 outputs (full sync; cloud is the source of truth for these)
aws s3 sync "s3://$S3_BUCKET/results/sprint_2/" "$LOCAL_RESULTS/sprint_2/" --delete
aws s3 sync "s3://$S3_BUCKET/results/sprint_4/" "$LOCAL_RESULTS/sprint_4/" --delete

# Logs (additive — keep history across runs by not using --delete)
aws s3 sync "s3://$S3_BUCKET/logs/" "$LOCAL_RESULTS/cloud_logs/"

# Sentinel files (DONE.json or ERROR.json + STATUS.json)
mkdir -p "$LOCAL_RESULTS/cloud_logs/state"
aws s3 sync "s3://$S3_BUCKET/state/" "$LOCAL_RESULTS/cloud_logs/state/" \
  --exclude "repo.tar.gz" --exclude "llm_cache.tar.gz" --exclude ".env"

echo
echo "[5_pull] ✅ Pull complete."
echo
echo "Sprint 2 outputs:"
find "$LOCAL_RESULTS/sprint_2" -name 'summary.json' -o -name '*_summary.json' 2>/dev/null | sort | sed 's/^/  /'
echo "Sprint 4 outputs:"
find "$LOCAL_RESULTS/sprint_4" -name 'summary.json' -o -name '*_summary.json' 2>/dev/null | sort | sed 's/^/  /'

echo
echo "If you're done, terminate the instance: bash cloud/laptop/6_teardown.sh"
