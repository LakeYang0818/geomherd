#!/bin/bash
# user_data.sh — runs once at instance boot as root.
# Placeholders __S3_BUCKET__, __AWS_REGION__, __RUN_SPRINT_4__,
# __SPRINT2_RUN_A__, __SPRINT2_FAIL_FAST__, __SPRINT2_EXIT_NONZERO_ON_FAIL__,
# __RUN_V34D_BETA_MINUS_ON_EC2__, __RUN_E1_V34D_ONLY__,
# __RUN_V34C_SPRINT3_BUNDLE__, __RUN_V34C_SPRINT3_BUNDLE_ONLY__,
# __RUN_SPRINT3_AFTER_V34C_BUNDLE__ are substituted by laptop/3_launch.sh.
#
# All output goes to /var/log/user-data.log so you can `cat` it after SSHing in.

set -eux
exec >> /var/log/user-data.log 2>&1

S3_BUCKET="__S3_BUCKET__"
AWS_REGION="__AWS_REGION__"
RUN_SPRINT_4="__RUN_SPRINT_4__"
SPRINT2_RUN_A="__SPRINT2_RUN_A__"
SPRINT2_FAIL_FAST="__SPRINT2_FAIL_FAST__"
SPRINT2_EXIT_NONZERO_ON_FAIL="__SPRINT2_EXIT_NONZERO_ON_FAIL__"
RUN_V34D_BETA_MINUS_ON_EC2="__RUN_V34D_BETA_MINUS_ON_EC2__"
RUN_E1_V34D_ONLY="__RUN_E1_V34D_ONLY__"
RUN_V34C_SPRINT3_BUNDLE="__RUN_V34C_SPRINT3_BUNDLE__"
RUN_V34C_SPRINT3_BUNDLE_ONLY="__RUN_V34C_SPRINT3_BUNDLE_ONLY__"
RUN_SPRINT3_AFTER_V34C_BUNDLE="__RUN_SPRINT3_AFTER_V34C_BUNDLE__"
RESULTS_SYNC_INTERVAL="__RESULTS_SYNC_INTERVAL__"
POST_RUN_GRACE="__POST_RUN_GRACE__"

REPO_DIR="/home/ec2-user/geomherd"
USER="ec2-user"

# ── 1. System packages ─────────────────────────────────────────────────────
dnf -y update
dnf -y install \
  git tmux htop tar gzip jq \
  python3.11 python3.11-pip python3.11-devel \
  gcc gcc-c++ make \
  awscli-2 || dnf -y install awscli

# Make `python3` and `pip` point to 3.11
alternatives --set python3 /usr/bin/python3.11 || true
ln -sf /usr/bin/python3.11 /usr/local/bin/python3
ln -sf /usr/bin/pip3.11    /usr/local/bin/pip3

# ── 2. Pull state from S3 (with retry — IAM role can take a moment to propagate) ──
mkdir -p "$REPO_DIR"
cd "$REPO_DIR"

for attempt in 1 2 3 4 5; do
  if aws s3 cp "s3://$S3_BUCKET/state/repo.tar.gz" /tmp/repo.tar.gz --region "$AWS_REGION"; then
    break
  fi
  echo "[bootstrap] S3 download failed, retry $attempt/5 in 15s"
  sleep 15
done

tar xzf /tmp/repo.tar.gz -C "$REPO_DIR"
rm -f /tmp/repo.tar.gz

# LLM cache (may be empty if user had no cache)
if aws s3 cp "s3://$S3_BUCKET/state/llm_cache.tar.gz" /tmp/llm_cache.tar.gz --region "$AWS_REGION"; then
  if [[ -s /tmp/llm_cache.tar.gz ]]; then
    tar xzf /tmp/llm_cache.tar.gz -C "$REPO_DIR"
    echo "[bootstrap] LLM cache restored"
  else
    echo "[bootstrap] LLM cache tarball empty — Sprint 2B will cold-call Bedrock"
    mkdir -p "$REPO_DIR/MAGeomHerd/cache/llm_responses"
  fi
  rm -f /tmp/llm_cache.tar.gz
fi

# .env (sanitized — no AWS keys)
aws s3 cp "s3://$S3_BUCKET/state/.env" "$REPO_DIR/.env" --region "$AWS_REGION" || true

# Pin region for everything
echo "AWS_DEFAULT_REGION=$AWS_REGION" >> "$REPO_DIR/.env"
echo "S3_BUCKET=$S3_BUCKET"           >> "$REPO_DIR/.env"

# Make ec2-user the owner before any pip/install runs
chown -R "$USER:$USER" "$REPO_DIR"

# ── 3. Python deps (as ec2-user, in a virtualenv to avoid system-package collisions) ──
sudo -u "$USER" -i bash <<'EOSU'
set -eux
cd /home/ec2-user/geomherd
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools

# Repo-root requirements (may be a superset of common/requirements.txt)
if [[ -f requirements.txt ]]; then
  pip install -r requirements.txt
elif [[ -f common/requirements.txt ]]; then
  pip install -r common/requirements.txt
fi

# Make sure boto3 is present (LLM client uses Bedrock via boto3)
pip install boto3
EOSU

# ── 4. Launch sprint runner in detached tmux as ec2-user ───────────────────
sudo -u "$USER" -i tmux new-session -d -s sprints \
  "cd $REPO_DIR && source .venv/bin/activate && \
   S3_BUCKET=$S3_BUCKET \
   AWS_DEFAULT_REGION=$AWS_REGION \
   RUN_SPRINT_4=$RUN_SPRINT_4 \
   SPRINT2_RUN_A=$SPRINT2_RUN_A \
   SPRINT2_FAIL_FAST=$SPRINT2_FAIL_FAST \
   SPRINT2_EXIT_NONZERO_ON_FAIL=$SPRINT2_EXIT_NONZERO_ON_FAIL \
   RUN_V34D_BETA_MINUS_ON_EC2=$RUN_V34D_BETA_MINUS_ON_EC2 \
   RUN_E1_V34D_ONLY=$RUN_E1_V34D_ONLY \
   RUN_V34C_SPRINT3_BUNDLE=$RUN_V34C_SPRINT3_BUNDLE \
   RUN_V34C_SPRINT3_BUNDLE_ONLY=$RUN_V34C_SPRINT3_BUNDLE_ONLY \
   RUN_SPRINT3_AFTER_V34C_BUNDLE=$RUN_SPRINT3_AFTER_V34C_BUNDLE \
   RESULTS_SYNC_INTERVAL=$RESULTS_SYNC_INTERVAL \
   POST_RUN_GRACE=$POST_RUN_GRACE \
   bash cloud/ec2/run_sprints.sh 2>&1 | tee -a /home/ec2-user/run_sprints.log"

echo "[bootstrap] tmux session 'sprints' started; ec2-user owns it."
echo "[bootstrap] Reattach with: sudo -u ec2-user tmux attach -t sprints"
echo "[bootstrap] Done at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
