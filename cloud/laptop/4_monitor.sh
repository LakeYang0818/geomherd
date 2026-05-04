#!/usr/bin/env bash
# 4_monitor.sh — poll S3 for the running sprint's status. Ctrl-C any time;
# the EC2 box keeps running independently. Exits 0 on DONE, 1 on ERROR.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "[4_monitor] S3_BUCKET not set." >&2
  exit 1
fi

POLL_INTERVAL="${POLL_INTERVAL:-30}"
LAST_LOG_SIZE=0
STALE_ERROR_WARNED=0

echo "[4_monitor] Watching s3://$S3_BUCKET/state/  (poll every ${POLL_INTERVAL}s, Ctrl-C to stop)"
echo

while :; do
  TS="$(date +%H:%M:%S)"

  # Status JSON from the runner
  STATUS_JSON="$(aws s3 cp "s3://$S3_BUCKET/state/STATUS.json" - 2>/dev/null || echo '{}')"
  STAGE="$(echo "$STATUS_JSON" | jq -r '.stage // "(no status yet)"' 2>/dev/null || echo "(no status)")"
  HEARTBEAT="$(echo "$STATUS_JSON" | jq -r '.heartbeat_utc // "—"' 2>/dev/null || echo "—")"
  STATUS_IID="$(echo "$STATUS_JSON" | jq -r '.instance_id // empty' 2>/dev/null || echo "")"

  # Log tail: only print new bytes since last poll
  LOG_TMP="$(mktemp)"
  if aws s3 cp "s3://$S3_BUCKET/logs/run_sprints.log" "$LOG_TMP" 2>/dev/null; then
    CURRENT_SIZE="$(wc -c < "$LOG_TMP" | tr -d ' ')"
    if (( CURRENT_SIZE > LAST_LOG_SIZE )); then
      tail -c +$((LAST_LOG_SIZE + 1)) "$LOG_TMP" | sed "s/^/[$TS] /"
      LAST_LOG_SIZE=$CURRENT_SIZE
    fi
  else
    echo "[$TS] stage=$STAGE  heartbeat=$HEARTBEAT  (no log yet — bootstrap still running)"
  fi
  rm -f "$LOG_TMP"

  # Sentinel checks
  if aws s3 ls "s3://$S3_BUCKET/state/DONE.json" >/dev/null 2>&1; then
    echo
    echo "[4_monitor] ✅ DONE sentinel found."
    aws s3 cp "s3://$S3_BUCKET/state/DONE.json" -
    echo
    echo "Next: bash cloud/laptop/5_pull_results.sh"
    exit 0
  fi

  if aws s3 ls "s3://$S3_BUCKET/state/ERROR.json" >/dev/null 2>&1; then
    ERROR_JSON="$(aws s3 cp "s3://$S3_BUCKET/state/ERROR.json" - 2>/dev/null || echo '{}')"
    ERROR_IID="$(echo "$ERROR_JSON" | jq -r '.instance_id // empty' 2>/dev/null || echo "")"
    # A new launch does not remove the previous run's ERROR.json; only treat as
    # fatal when it belongs to the same instance as STATUS (current runner).
    if [[ -n "$STATUS_IID" && -n "$ERROR_IID" && "$ERROR_IID" != "$STATUS_IID" ]]; then
      if (( STALE_ERROR_WARNED == 0 )); then
        echo "[$TS] [4_monitor] NOTE: ignoring stale ERROR.json (instance $ERROR_IID); live runner is $STATUS_IID"
        STALE_ERROR_WARNED=1
      fi
    else
      echo
      echo "[4_monitor] ❌ ERROR sentinel found (instance_id=$ERROR_IID)."
      echo "$ERROR_JSON" | jq .
      echo
      echo "  SSH in to debug:"
      if [[ -f "$CLOUD_DIR/.last_instance_ip" ]]; then
        IP="$(cat "$CLOUD_DIR/.last_instance_ip")"
        echo "    ssh -i ~/.ssh/${EC2_KEY_NAME}.pem ec2-user@$IP -t 'tmux attach -t sprints'"
      fi
      echo "  Pull partial results: bash cloud/laptop/5_pull_results.sh"
      exit 1
    fi
  fi

  sleep "$POLL_INTERVAL"
done
