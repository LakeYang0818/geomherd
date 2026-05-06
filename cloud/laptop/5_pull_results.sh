#!/usr/bin/env bash
# 5_pull_results.sh — sync cloud results from S3 back to local.
#
# Pulls into MAGeomHerd/results/sprint_{2,4}/, E1_v34d_cws_binary/ (when present
# on S3), E2_n_scaling_* bundles (binary + kNN), and cloud-side logs into
# MAGeomHerd/results/cloud_logs/.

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

# E1 v34d headline bundle (written under MAGeomHerd/results/ on EC2; synced to
# s3://$S3_BUCKET/results/E1_v34d_cws_binary/ by run_sprints background sync)
if aws s3 ls "s3://$S3_BUCKET/results/E1_v34d_cws_binary/" &>/dev/null; then
  mkdir -p "$LOCAL_RESULTS/E1_v34d_cws_binary"
  echo "[5_pull] s3://$S3_BUCKET/results/E1_v34d_cws_binary/  →  $LOCAL_RESULTS/E1_v34d_cws_binary/"
  aws s3 sync "s3://$S3_BUCKET/results/E1_v34d_cws_binary/" \
    "$LOCAL_RESULTS/E1_v34d_cws_binary/" --delete
else
  echo "[5_pull] (skip) no s3://$S3_BUCKET/results/E1_v34d_cws_binary/"
fi

# E2 N-scaling (binary + kNN diagnostic): required before laptop aggregation of figN / macros.
bash "$SCRIPT_DIR/sync_e2_n_scaling_results.sh"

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
echo "E1 v34d (if pulled):"
if [[ -f "$LOCAL_RESULTS/E1_v34d_cws_binary/extended_metrics_panel.json" ]]; then
  echo "  $LOCAL_RESULTS/E1_v34d_cws_binary/extended_metrics_panel.json"
else
  echo "  (none — re-run this script after E1-only EC2 run, or check S3 prefix)"
fi
echo "E2 N-scaling (for figN / n_scaling_summary.json):"
for n in E2_n_scaling_N66 E2_n_scaling_N200 E2_n_scaling_N500; do
  p="$LOCAL_RESULTS/$n/per_trajectory.csv"
  if [[ -f "$p" ]]; then echo "  $p"; fi
done
echo "If you're done, terminate the instance: bash cloud/laptop/6_teardown.sh"
