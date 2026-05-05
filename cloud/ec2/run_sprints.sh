#!/usr/bin/env bash
# run_sprints.sh — runs on the EC2 box inside the 'sprints' tmux session.
#
#   1. starts a background results-sync loop (results → S3 every N seconds)
#   2. starts a background log-sync loop (this script's stdout → S3 every 60 s)
#   3. if RUN_E1_V34D_ONLY=1: runs cloud/ec2/run_e1_v34d_headline.sh only (skip sprints)
#   4. if RUN_V34C_SPRINT3_BUNDLE_ONLY=1: runs v34c Sprint3 bundle (+ optional Sprint 3); DONE
#   5. else: runs sprint2/run_sprint2_all.sh
#   6. if RUN_V34C_SPRINT3_BUNDLE=1: runs cloud/ec2/run_v34c_sprint3_bundle.sh before Sprint 4
#   7. on success, runs sprint4/run_sprint4_all.sh (unless RUN_SPRINT_4=0)
#   8. final S3 sync
#   9. writes DONE.json or ERROR.json sentinel
#  10. waits POST_RUN_GRACE seconds, then `sudo shutdown -h now`

set -uo pipefail
# Note: we deliberately don't `set -e` at the top — we want to continue past
# a sprint failure, write ERROR.json, and still run the post-run grace + shutdown.

# BLAS thread caps (2026-05-03) — export before any Python child inherits env.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# Default headline E1 config (binary + LP). Override for cosine ablation, e.g.:
#   E1_CONFIG=MAGeomHerd/configs/E1_headtohead_v34c_cws_cosine_ablation.yaml
export E1_CONFIG="${E1_CONFIG:-MAGeomHerd/configs/E1_headtohead_v34d_cws_binary.yaml}"
# Sprint 2 priority flags (must be exported — user_data passes them from cloud/config.env).
export SPRINT2_RUN_A="${SPRINT2_RUN_A:-0}"
export SPRINT2_FAIL_FAST="${SPRINT2_FAIL_FAST:-0}"
export RUN_V34C_SPRINT3_BUNDLE="${RUN_V34C_SPRINT3_BUNDLE:-0}"
export RUN_V34C_SPRINT3_BUNDLE_ONLY="${RUN_V34C_SPRINT3_BUNDLE_ONLY:-0}"
export RUN_SPRINT3_AFTER_V34C_BUNDLE="${RUN_SPRINT3_AFTER_V34C_BUNDLE:-0}"

REPO_DIR="/home/ec2-user/geomherd"
LOG_FILE="/home/ec2-user/run_sprints.log"
S3_LOG="s3://$S3_BUCKET/logs/run_sprints.log"
RESULTS_DIR="$REPO_DIR/MAGeomHerd/results"

cd "$REPO_DIR"

# Copy sprint3 task outputs into MAGeomHerd/results/ (paper_assets default load path).
sync_sprint3_into_mageom() {
  local src="$REPO_DIR/results/sprint_3"
  local dst="$REPO_DIR/MAGeomHerd/results/sprint_3"
  [[ -d "$src" ]] || return 0
  mkdir -p "$dst"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "$src/" "$dst/"
  else
    cp -a "$src/." "$dst/"
  fi
}

# ── helpers ────────────────────────────────────────────────────────────────
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# IMDSv2 (token) + IMDSv1 fallback — v1 alone often returns 401 on modern AL2023.
ec2_instance_id() {
  local token id
  token=$(curl -sS -m 2 -X PUT "http://169.254.169.254/latest/api/token" \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 21600" 2>/dev/null) || true
  if [[ -n "$token" ]]; then
    id=$(curl -sS -m 2 -H "X-aws-ec2-metadata-token: $token" \
      "http://169.254.169.254/latest/meta-data/instance-id" 2>/dev/null) || true
  fi
  if [[ -z "$id" || "$id" == *"401"* || "$id" == *"404"* ]]; then
    id=$(curl -sS -m 2 "http://169.254.169.254/latest/meta-data/instance-id" 2>/dev/null) || true
  fi
  echo "${id:-unknown}"
}

write_status() {
  # write_status <stage> [<extra-json>]
  local stage="$1"
  local extra="${2:-}"
  local body
  body="{\"stage\":\"$stage\",\"heartbeat_utc\":\"$(ts)\",\"instance_id\":\"$(ec2_instance_id)\""
  if [[ -n "$extra" ]]; then body+=",\"extra\":$extra"; fi
  body+="}"
  echo "$body" | aws s3 cp - "s3://$S3_BUCKET/state/STATUS.json" --quiet 2>/dev/null || true
}

sync_results() {
  aws s3 sync "$RESULTS_DIR/" "s3://$S3_BUCKET/results/" \
    --exclude "*.DS_Store" --quiet 2>/dev/null || true
}

sync_log() {
  aws s3 cp "$LOG_FILE" "$S3_LOG" --quiet 2>/dev/null || true
}

write_sentinel() {
  # write_sentinel <DONE|ERROR> <message>
  local kind="$1" msg="$2"
  local body
  body=$(cat <<EOF
{
  "kind": "$kind",
  "message": "$msg",
  "completed_utc": "$(ts)",
  "instance_id": "$(ec2_instance_id)"
}
EOF
)
  echo "$body" | aws s3 cp - "s3://$S3_BUCKET/state/${kind}.json" --quiet 2>/dev/null || true
}

# ── kick off background sync loops ─────────────────────────────────────────
echo "[$(ts)] run_sprints starting"
write_status "starting"

(
  while :; do
    sync_results
    sync_log
    sleep "${RESULTS_SYNC_INTERVAL:-300}"
  done
) &
SYNC_PID=$!

(
  while :; do
    sync_log
    sleep 60
  done
) &
LOG_PID=$!

cleanup_bg() {
  kill "$SYNC_PID" "$LOG_PID" "${SPRINT2_HB_PID:-}" "${SPRINT4_HB_PID:-}" 2>/dev/null || true
}
trap cleanup_bg EXIT

# ── E1 v34d headline only (skip Sprint 2 / 4) ───────────────────────────────
if [[ "${RUN_E1_V34D_ONLY:-0}" == "1" ]]; then
  echo "[$(ts)] RUN_E1_V34D_ONLY=1 — E1 headline + optional publication tables only"
  write_status "e1_v34d_running"
  set +e
  bash "$REPO_DIR/cloud/ec2/run_e1_v34d_headline.sh" >>"$LOG_FILE" 2>&1
  E1_RC=$?
  set -e
  sync_results
  sync_log
  if (( E1_RC != 0 )); then
    write_status "e1_v34d_failed" "{\"rc\":$E1_RC}"
    write_sentinel "ERROR" "E1 v34d headline run failed (exit $E1_RC)"
    echo "[$(ts)] E1 failed; see $LOG_FILE"
    echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown."
    sleep "${POST_RUN_GRACE:-1800}"
    sync_log
    sudo shutdown -h now
    exit "$E1_RC"
  fi
  echo "[$(ts)] === E1 V34D HEADLINE COMPLETE ==="
  write_status "complete"
  sync_results
  sync_log
  write_sentinel "DONE" "E1 v34d headline run complete"
  echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown."
  echo "[$(ts)] Pull results: bash cloud/laptop/5_pull_results.sh"
  sleep "${POST_RUN_GRACE:-1800}"
  sync_log
  sudo shutdown -h now
  exit 0
fi

# ── v34c Sprint 3 bundle only (skip Sprint 2 / 4) ──────────────────────────
# Requires MAGeomHerd/results/E1_v34c_cws_scale2/{config_used.yaml,raw_results.json}
# on the instance (sync from laptop/S3 before launch, or run E1 on EC2 first).
if [[ "${RUN_V34C_SPRINT3_BUNDLE_ONLY:-0}" == "1" ]]; then
  echo "[$(ts)] RUN_V34C_SPRINT3_BUNDLE_ONLY=1 — v34c per-seed npz for REALIZED Sprint 3"
  write_status "v34c_bundle_only_running"
  set +e
  bash "$REPO_DIR/cloud/ec2/run_v34c_sprint3_bundle.sh" >>"$LOG_FILE" 2>&1
  BUNDLE_RC=$?
  set -e
  sync_results
  sync_log
  if (( BUNDLE_RC != 0 )); then
    write_status "v34c_bundle_failed" "{\"rc\":$BUNDLE_RC}"
    write_sentinel "ERROR" "v34c Sprint3 bundle failed (exit $BUNDLE_RC)"
    echo "[$(ts)] bundle failed; see $LOG_FILE"
    sleep "${POST_RUN_GRACE:-1800}"
    sync_log
    sudo shutdown -h now
    exit "$BUNDLE_RC"
  fi
  if [[ "${RUN_SPRINT3_AFTER_V34C_BUNDLE:-0}" == "1" ]]; then
    echo "[$(ts)] RUN_SPRINT3_AFTER_V34C_BUNDLE=1 — Sprint 3 tasks"
    write_status "sprint3_running"
    set +e
    FORCE=1 bash "$REPO_DIR/sprint3/run_sprint3_all.sh" >>"$LOG_FILE" 2>&1
    SPRINT3_RC=$?
    set -e
    sync_sprint3_into_mageom
    sync_results
    sync_log
    if (( SPRINT3_RC != 0 )); then
      write_status "sprint3_failed" "{\"rc\":$SPRINT3_RC}"
      write_sentinel "ERROR" "Sprint 3 failed after bundle (exit $SPRINT3_RC)"
      sleep "${POST_RUN_GRACE:-1800}"
      sync_log
      sudo shutdown -h now
      exit "$SPRINT3_RC"
    fi
  fi
  echo "[$(ts)] === V34C SPRINT3 BUNDLE (ONLY) COMPLETE ==="
  write_status "complete"
  sync_results
  sync_log
  write_sentinel "DONE" "v34c Sprint3 bundle (only) complete"
  sleep "${POST_RUN_GRACE:-1800}"
  sync_log
  sudo shutdown -h now
  exit 0
fi

# ── Sprint 2 ───────────────────────────────────────────────────────────────
SPRINT2_START="$(ts)"
echo "[$(ts)] === SPRINT 2 START ==="
write_status "sprint2_running"

(
  while sleep "${SPRINT2_HEARTBEAT_INTERVAL:-120}"; do
    write_status "sprint2_running" "{\"inner_heartbeat\":true,\"spr\":\"2\"}"
  done
) &
SPRINT2_HB_PID=$!

set +e
bash sprint2/run_sprint2_all.sh
SPRINT2_RC=$?
set -e

kill "${SPRINT2_HB_PID}" 2>/dev/null || true
unset SPRINT2_HB_PID

echo "[$(ts)] === SPRINT 2 EXIT CODE: $SPRINT2_RC ==="
sync_results
sync_log

if (( SPRINT2_RC != 0 )); then
  write_status "sprint2_failed" "{\"rc\":$SPRINT2_RC}"
  write_sentinel "ERROR" "Sprint 2 failed with exit code $SPRINT2_RC"
  echo "[$(ts)] Sprint 2 failed; skipping Sprint 4."
  echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown so you can SSH in."
  sleep "${POST_RUN_GRACE:-1800}"
  sync_log
  sudo shutdown -h now
  exit $SPRINT2_RC
fi

# ── v34c Sprint 3 bundle (optional; after Sprint 2, before Sprint 4) ────────
if [[ "${RUN_V34C_SPRINT3_BUNDLE:-0}" == "1" ]]; then
  echo "[$(ts)] RUN_V34C_SPRINT3_BUNDLE=1 — materializing v34c per-seed npz"
  write_status "v34c_sprint3_bundle"
  set +e
  bash "$REPO_DIR/cloud/ec2/run_v34c_sprint3_bundle.sh" >>"$LOG_FILE" 2>&1
  BUNDLE_RC=$?
  set -e
  sync_results
  sync_log
  if (( BUNDLE_RC != 0 )); then
    write_status "v34c_bundle_failed" "{\"rc\":$BUNDLE_RC}"
    write_sentinel "ERROR" "v34c Sprint3 bundle failed (exit $BUNDLE_RC) after Sprint 2"
    echo "[$(ts)] bundle failed; see $LOG_FILE"
    sleep "${POST_RUN_GRACE:-1800}"
    sync_log
    sudo shutdown -h now
    exit "$BUNDLE_RC"
  fi
  if [[ "${RUN_SPRINT3_AFTER_V34C_BUNDLE:-0}" == "1" ]]; then
    echo "[$(ts)] RUN_SPRINT3_AFTER_V34C_BUNDLE=1 — Sprint 3 tasks"
    write_status "sprint3_running"
    set +e
    FORCE=1 bash "$REPO_DIR/sprint3/run_sprint3_all.sh" >>"$LOG_FILE" 2>&1
    SPRINT3_RC=$?
    set -e
    sync_sprint3_into_mageom
    sync_results
    sync_log
    if (( SPRINT3_RC != 0 )); then
      write_status "sprint3_failed" "{\"rc\":$SPRINT3_RC}"
      write_sentinel "ERROR" "Sprint 3 failed after bundle (exit $SPRINT3_RC)"
      sleep "${POST_RUN_GRACE:-1800}"
      sync_log
      sudo shutdown -h now
      exit "$SPRINT3_RC"
    fi
  fi
fi

# ── Sprint 4 (optional) ────────────────────────────────────────────────────
if [[ "${RUN_SPRINT_4:-1}" == "1" ]]; then
  SPRINT4_START="$(ts)"
  echo "[$(ts)] === SPRINT 4 START ==="
  write_status "sprint4_running"

  (
    while sleep "${SPRINT4_HEARTBEAT_INTERVAL:-180}"; do
      write_status "sprint4_running" "{\"inner_heartbeat\":true,\"spr\":\"4\"}"
    done
  ) &
  SPRINT4_HB_PID=$!

  set +e
  bash sprint4/run_sprint4_all.sh
  SPRINT4_RC=$?
  set -e

  kill "${SPRINT4_HB_PID}" 2>/dev/null || true
  unset SPRINT4_HB_PID

  echo "[$(ts)] === SPRINT 4 EXIT CODE: $SPRINT4_RC ==="
  sync_results
  sync_log

  if (( SPRINT4_RC != 0 )); then
    write_status "sprint4_failed" "{\"rc\":$SPRINT4_RC}"
    write_sentinel "ERROR" "Sprint 4 failed with exit code $SPRINT4_RC (Sprint 2 succeeded)"
    echo "[$(ts)] Sprint 4 failed."
    echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown so you can SSH in."
    sleep "${POST_RUN_GRACE:-1800}"
    sync_log
    sudo shutdown -h now
    exit $SPRINT4_RC
  fi
else
  echo "[$(ts)] RUN_SPRINT_4=0 — skipping Sprint 4."
fi

# ── v34d β⁻ subcritical + honest macros (optional; must run on EC2 per policy) ──
if [[ "${RUN_V34D_BETA_MINUS_ON_EC2:-0}" == "1" ]]; then
  echo "[$(ts)] === V34D β⁻ (subcritical cache + beta_minus_detector_v2) ==="
  write_status "v34d_beta_minus"
  set +e
  bash "$REPO_DIR/cloud/ec2/run_v34d_beta_minus.sh" >>"$LOG_FILE" 2>&1
  V34D_RC=$?
  set -e
  sync_results
  sync_log
  if (( V34D_RC != 0 )); then
    write_status "v34d_beta_minus_failed" "{\"rc\":$V34D_RC}"
    write_sentinel "ERROR" "v34d β⁻ pipeline failed with exit code $V34D_RC (sprints succeeded)"
    echo "[$(ts)] v34d β⁻ failed; see $LOG_FILE and cloud/ec2/run_v34d_beta_minus.sh"
    echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown so you can SSH in."
    sleep "${POST_RUN_GRACE:-1800}"
    sync_log
    sudo shutdown -h now
    exit "$V34D_RC"
  fi
  echo "[$(ts)] v34d β⁻ complete (rc=0)"
fi

# ── Success ────────────────────────────────────────────────────────────────
echo "[$(ts)] === ALL SPRINTS COMPLETE ==="
write_status "complete"
sync_results
sync_log
write_sentinel "DONE" "All sprints complete"

echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown."
echo "[$(ts)] Pull results now from your laptop: bash cloud/laptop/5_pull_results.sh"
sleep "${POST_RUN_GRACE:-1800}"

sync_log
echo "[$(ts)] Shutting down."
sudo shutdown -h now
