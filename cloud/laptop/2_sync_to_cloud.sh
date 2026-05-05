#!/usr/bin/env bash
# 2_sync_to_cloud.sh — package repo + LLM cache + sanitized .env, upload to S3.
#
# Repo tarball excludes: .git, __pycache__, .DS_Store, archive/, paper/figures,
# results, caches.  We include paper/main.tex + auto/ + tables/ so Sprint 2E
# can patch the manuscript on EC2; figure PNGs stay on your laptop.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$CLOUD_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "[2_sync] S3_BUCKET not set in config.env. Run 1_setup_aws.sh first." >&2
  exit 1
fi

echo "[2_sync] Repo:    $REPO_ROOT"
echo "[2_sync] Bucket:  s3://$S3_BUCKET"

STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT

# ── 1. Repo tarball ─────────────────────────────────────────────────────────
REPO_TAR="$STAGING/repo.tar.gz"
echo "[2_sync] Building repo tarball (excluding .git, caches, archive/, paper/figures, results/)"
tar czf "$REPO_TAR" -C "$REPO_ROOT" \
  --exclude=".git" \
  --exclude="__pycache__" \
  --exclude=".pytest_cache" \
  --exclude=".DS_Store" \
  --exclude="*.pyc" \
  --exclude="archive" \
  --exclude="paper/figures" \
  --exclude="MAGeomHerd/cache/llm_responses" \
  --exclude="MAGeomHerd/cache/llm_cost_ledger.jsonl" \
  --exclude="MAGeomHerd/results/sprint_2" \
  --exclude="MAGeomHerd/results/sprint_4" \
  --exclude=".venv" \
  --exclude="venv" \
  --exclude="cloud/.last_*" \
  .
REPO_SIZE_MB="$(du -m "$REPO_TAR" | cut -f1)"
echo "[2_sync] Repo tarball: ${REPO_SIZE_MB} MB"

# ── 2. LLM cache tarball (separate so we don't re-upload it on every code edit) ──
CACHE_DIR="$REPO_ROOT/MAGeomHerd/cache"
CACHE_TAR="$STAGING/llm_cache.tar.gz"
if [[ -d "$CACHE_DIR/llm_responses" ]]; then
  CACHE_COUNT="$(find "$CACHE_DIR/llm_responses" -name '*.json' | wc -l | tr -d ' ')"
  echo "[2_sync] Packing LLM cache: $CACHE_COUNT entries"
  tar czf "$CACHE_TAR" -C "$REPO_ROOT" \
    "MAGeomHerd/cache/llm_responses" \
    $( [[ -f "$REPO_ROOT/MAGeomHerd/cache/llm_cost_ledger.jsonl" ]] && \
       echo "MAGeomHerd/cache/llm_cost_ledger.jsonl" )
  CACHE_SIZE_MB="$(du -m "$CACHE_TAR" | cut -f1)"
  echo "[2_sync] LLM cache tarball: ${CACHE_SIZE_MB} MB"
else
  echo "[2_sync] WARNING: no LLM cache found at $CACHE_DIR/llm_responses"
  echo "[2_sync]          Sprint 2B will cold-call Bedrock (~\$10–15 instead of ~\$0)"
  : > "$CACHE_TAR"   # empty placeholder so the EC2 bootstrap doesn't fail
fi

# ── 3. .env sanitized (strip AWS_* keys) ───────────────────────────────────
ENV_SRC="$REPO_ROOT/.env"
ENV_OUT="$STAGING/.env"
if [[ -f "$ENV_SRC" ]]; then
  echo "[2_sync] Sanitizing .env (stripping AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN)"
  grep -v -E '^(AWS_ACCESS_KEY_ID|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|AWS_PROFILE)=' "$ENV_SRC" > "$ENV_OUT" || true
  # Always force the region the EC2 box should use.
  if ! grep -q '^AWS_DEFAULT_REGION=' "$ENV_OUT"; then
    echo "AWS_DEFAULT_REGION=$AWS_REGION" >> "$ENV_OUT"
  fi
else
  echo "[2_sync] No .env at repo root; uploading minimal stub with region only"
  echo "AWS_DEFAULT_REGION=$AWS_REGION" > "$ENV_OUT"
fi

# ── 4. Upload to S3 ─────────────────────────────────────────────────────────
echo "[2_sync] Uploading to s3://$S3_BUCKET/state/"
aws s3 cp "$REPO_TAR"  "s3://$S3_BUCKET/state/repo.tar.gz"      --only-show-errors
aws s3 cp "$CACHE_TAR" "s3://$S3_BUCKET/state/llm_cache.tar.gz" --only-show-errors
aws s3 cp "$ENV_OUT"   "s3://$S3_BUCKET/state/.env"             --only-show-errors

# Stamp the upload time so the EC2 box can verify freshness.
echo "{\"uploaded_at\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"repo_mb\":$REPO_SIZE_MB}" \
  | aws s3 cp - "s3://$S3_BUCKET/state/upload.json" --only-show-errors

echo
echo "[2_sync] ✅ Upload complete."
echo "  s3://$S3_BUCKET/state/repo.tar.gz"
echo "  s3://$S3_BUCKET/state/llm_cache.tar.gz"
echo "  s3://$S3_BUCKET/state/.env  (sanitized)"
echo
echo "Next: bash cloud/laptop/3_launch.sh"
