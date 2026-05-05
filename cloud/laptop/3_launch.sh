set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
unset RUN_SPRINT_4 SPRINT2_RUN_A SPRINT2_FAIL_FAST \
  RUN_V34D_BETA_MINUS_ON_EC2 RUN_E1_V34D_ONLY \
  RUN_V34C_SPRINT3_BUNDLE RUN_V34C_SPRINT3_BUNDLE_ONLY RUN_SPRINT3_AFTER_V34C_BUNDLE \
  SPRINT2_EXIT_NONZERO_ON_FAIL \
  RESULTS_SYNC_INTERVAL POST_RUN_GRACE
source "$CLOUD_DIR/config.env"

if [[ -z "${S3_BUCKET:-}" || -z "${EC2_SG_ID:-}" ]]; then
  echo "[3_launch] config.env missing S3_BUCKET or EC2_SG_ID. Run 1_setup_aws.sh first." >&2
  exit 1
fi

INSTANCE_TYPE="${INSTANCE_TYPE:-c7i.8xlarge}"

AMI_ID="$(aws ssm get-parameter --region "$AWS_REGION" \
  --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --query 'Parameter.Value' --output text)"
echo "[3_launch] AMI: $AMI_ID (Amazon Linux 2023, x86_64)"

USER_DATA_TPL="$CLOUD_DIR/ec2/user_data.sh"
USER_DATA_RENDERED="$(mktemp)"
sed \
  -e "s|__S3_BUCKET__|$S3_BUCKET|g" \
  -e "s|__AWS_REGION__|$AWS_REGION|g" \
  -e "s|__RUN_SPRINT_4__|${RUN_SPRINT_4:-1}|g" \
  -e "s|__SPRINT2_RUN_A__|${SPRINT2_RUN_A:-0}|g" \
  -e "s|__SPRINT2_FAIL_FAST__|${SPRINT2_FAIL_FAST:-0}|g" \
  -e "s|__SPRINT2_EXIT_NONZERO_ON_FAIL__|${SPRINT2_EXIT_NONZERO_ON_FAIL:-0}|g" \
  -e "s|__RUN_V34D_BETA_MINUS_ON_EC2__|${RUN_V34D_BETA_MINUS_ON_EC2:-0}|g" \
  -e "s|__RUN_E1_V34D_ONLY__|${RUN_E1_V34D_ONLY:-0}|g" \
  -e "s|__RUN_V34C_SPRINT3_BUNDLE__|${RUN_V34C_SPRINT3_BUNDLE:-0}|g" \
  -e "s|__RUN_V34C_SPRINT3_BUNDLE_ONLY__|${RUN_V34C_SPRINT3_BUNDLE_ONLY:-0}|g" \
  -e "s|__RUN_SPRINT3_AFTER_V34C_BUNDLE__|${RUN_SPRINT3_AFTER_V34C_BUNDLE:-0}|g" \
  -e "s|__RESULTS_SYNC_INTERVAL__|${RESULTS_SYNC_INTERVAL:-300}|g" \
  -e "s|__POST_RUN_GRACE__|${POST_RUN_GRACE:-1800}|g" \
  "$USER_DATA_TPL" > "$USER_DATA_RENDERED"

# ── Launch ──────────────────────────────────────────────────────────────────
echo "[3_launch] Launching $INSTANCE_TYPE in $AWS_REGION"
INSTANCE_JSON="$(aws ec2 run-instances \
  --region "$AWS_REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --key-name "$EC2_KEY_NAME" \
  --security-group-ids "$EC2_SG_ID" \
  --iam-instance-profile "Name=$EC2_ROLE_NAME" \
  --instance-initiated-shutdown-behavior stop \
  --user-data "file://$USER_DATA_RENDERED" \
  --block-device-mappings "[{
    \"DeviceName\":\"/dev/xvda\",
    \"Ebs\":{
      \"VolumeSize\":${EBS_VOLUME_SIZE:-200},
      \"VolumeType\":\"gp3\",
      \"DeleteOnTermination\":true,
      \"Encrypted\":true
    }
  }]" \
  --tag-specifications "ResourceType=instance,Tags=[
    {Key=Project,Value=geomherd},
    {Key=Role,Value=sprint-runner},
    {Key=Name,Value=geomherd-sprint-runner}
  ]" \
  --output json)"

rm -f "$USER_DATA_RENDERED"

INSTANCE_ID="$(echo "$INSTANCE_JSON" | jq -r '.Instances[0].InstanceId')"
echo "$INSTANCE_ID" > "$CLOUD_DIR/.last_instance_id"
echo "[3_launch] Instance ID: $INSTANCE_ID"

# ── Wait for public IP ──────────────────────────────────────────────────────
echo "[3_launch] Waiting for instance to enter running state…"
aws ec2 wait instance-running --region "$AWS_REGION" --instance-ids "$INSTANCE_ID"

PUBLIC_IP="$(aws ec2 describe-instances --region "$AWS_REGION" \
  --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)"
echo "$PUBLIC_IP" > "$CLOUD_DIR/.last_instance_ip"

# ── Summary ─────────────────────────────────────────────────────────────────
PEM="$HOME/.ssh/${EC2_KEY_NAME}.pem"
cat <<EOF

[3_launch] ✅ Instance running.
  Instance ID:   $INSTANCE_ID
  Public IP:     $PUBLIC_IP
  Type:          $INSTANCE_TYPE
  S3 bucket:     s3://$S3_BUCKET

  SSH:
    ssh -i $PEM ec2-user@$PUBLIC_IP
  Attach the running tmux session (after ~3-5 min for bootstrap):
    ssh -i $PEM ec2-user@$PUBLIC_IP -t 'tmux attach -t sprints'

The instance is now bootstrapping. Bootstrap takes ~3–5 min (yum + pip install).
Sprint 2 starts as soon as bootstrap completes; Sprint 4 chains on after.

Next: bash cloud/laptop/4_monitor.sh
EOF
