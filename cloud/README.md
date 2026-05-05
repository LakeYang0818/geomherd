# Cloud runbook — Sprint 2 + Sprint 4 on EC2

Run the long sprints on AWS EC2 so the laptop is free. Existing local flow is unchanged; everything in this folder is additive.

## Architecture

```
┌─────────────────┐                    ┌──────────────────────┐
│  Your laptop    │                    │  AWS account         │
│                 │                    │                      │
│  aws CLI        │ ──── 1_setup ───>  │  S3 bucket           │
│  (IAM user)     │                    │  IAM role + profile  │
│                 │                    │  EC2 keypair + SG    │
│                 │ ──── 2_sync ───>   │  s3://.../state/     │
│                 │                    │    repo.tar.gz       │
│                 │                    │    llm_cache.tar.gz  │
│                 │                    │    .env (sanitized)  │
│                 │                    │                      │
│                 │ ──── 3_launch ──>  │  EC2 c7i.8xlarge     │
│                 │                    │  (instance role)     │
│                 │                    │    └─ tmux: sprint2  │
│                 │                    │       → sprint4      │
│                 │ <─── 4_monitor ─── │  s3://.../logs/      │
│                 │                    │  s3://.../results/   │
│                 │ <─── 5_pull ─────  │  s3://.../DONE       │
│                 │ ──── 6_teardown ─> │  (terminate EC2)     │
└─────────────────┘                    └──────────────────────┘
```

The instance writes results to S3 every 5 minutes from a background sync loop; on completion it writes a `DONE` sentinel and stops itself. You pull results from S3 and terminate.

## Before first launch (read this)

1. **Bedrock model access (us-east-1).** Default model id is `us.anthropic.claude-opus-4-6-v1` in `common/abm/llm_client.py` (change via `LLMClientConfig` / env if your project overrides it). Console → Bedrock → **Model access** → enable that model. A warm LLM cache avoids most Sprint 2B calls, but Sprint 4 S1’s θ_LLM sweep introduces **new** cache keys — Bedrock must be allowed.

2. **Your IAM user during `1_setup_aws.sh`.** Setup creates roles and instance profiles. If you hit `iam:CreateRole` AccessDenied, temporarily attach **IAMFullAccess** + **PowerUserAccess** to your IAM user, run setup once, then detach. The EC2 box never receives these policies.

3. **Instance type and vCPU quota.** Default `c7i.8xlarge` (32 vCPU) is enough for the full pipeline including Sprint 4 S1 (**720** sensitivity runs). For S1 wall time about **1.5 h** instead of **~3 h**, set `INSTANCE_TYPE=c7i.8xlarge` in `cloud/config.env` **before** `3_launch.sh`. Some new accounts cap on-demand vCPU at **5**; if `RunInstances` fails on quota, open **Service Quotas** → EC2 and request a bump (often minutes).

4. **LLM cache in `2_sync_to_cloud.sh`.** You should see `Packing LLM cache: … entries` (full repo cache is **496** JSON files under `MAGeomHerd/cache/llm_responses/`). If you see **WARNING: no LLM cache found**, Sprint 2B can cold-call Bedrock (~**$10–15**). Confirm the directory exists on the laptop before syncing.

5. **Stopped instance vs terminated + EBS.** On success or failure, `run_sprints.sh` writes `DONE.json` or `ERROR.json`, waits `POST_RUN_GRACE` (default **1800 s**), then `shutdown -h now`. The instance **stops**; the **root EBS volume persists**. Billing for stopped-instance storage is small but not zero (~**$0.50/day** at 200 GB gp3). Always run **`cloud/laptop/6_teardown.sh`** when finished to **terminate** the instance and release the volume unless you intentionally keep it for debugging.

See also the short checklist at the repo root: `CLOUD_DEPLOYMENT_SUMMARY.md`.

## Prerequisites

1. **`aws configure` already done** — you have it (us-east-1, IAM user keys).
2. **Your IAM user can create resources.** Easiest test: managed policies `PowerUserAccess` + `IAMFullAccess` cover the setup. If you have something tighter, the minimum is:
   - `iam:CreateRole`, `iam:PutRolePolicy`, `iam:CreateInstanceProfile`, `iam:AddRoleToInstanceProfile`, `iam:PassRole`
   - `ec2:CreateKeyPair`, `ec2:CreateSecurityGroup`, `ec2:AuthorizeSecurityGroupIngress`, `ec2:RunInstances`, `ec2:DescribeInstances`, `ec2:DescribeImages`, `ec2:TerminateInstances`, `ec2:CreateTags`
   - `s3:CreateBucket`, `s3:PutBucketEncryption`, `s3:PutBucketVersioning`, `s3:PutObject`, `s3:GetObject`, `s3:ListBucket`, `s3:DeleteObject`
   - `ssm:GetParameter` (for AMI lookup)
3. **Bedrock model access** — see **Before first launch** above (default model `us.anthropic.claude-opus-4-6-v1`).
4. **`jq` and `tar` installed locally** (they almost certainly are).

## Usage

### One-time setup

```bash
cd <repo-root>
cp cloud/config.env.example cloud/config.env
# edit cloud/config.env if you want a non-default instance type or bucket suffix
bash cloud/laptop/1_setup_aws.sh
```

This is idempotent — re-running on an already-set-up account is a no-op. It creates:
- An S3 bucket: `geomherd-<account-id>-<region>` (encrypted, versioned, private)
- An IAM role `geomherd-ec2-runner` + instance profile of the same name
- An EC2 keypair `geomherd-runner` (PEM saved to `~/.ssh/geomherd-runner.pem`, mode 400)
- A security group `geomherd-runner-sg` with SSH from your current public IP

### Every run

```bash
bash cloud/laptop/2_sync_to_cloud.sh   # ~1–3 min depending on link speed; mostly the LLM cache
bash cloud/laptop/3_launch.sh          # ~30 s; prints instance ID and SSH command
bash cloud/laptop/4_monitor.sh         # tails logs from S3 every 30 s; Ctrl-C any time
# … wait until 4_monitor reports DONE …
bash cloud/laptop/5_pull_results.sh    # ~1 min
bash cloud/laptop/6_teardown.sh        # terminates the instance
```

Or, all-in-one for setup + sync + launch:
```bash
bash cloud/run_all.sh
```

### What the EC2 box actually does

`cloud/ec2/user_data.sh` (passed as EC2 user-data on launch) runs once at boot:
1. Installs Python 3.11, build tools, git, tmux
2. Pulls `repo.tar.gz`, `llm_cache.tar.gz`, `.env` from S3 into `/home/ec2-user/geomherd/`
3. `pip install -r requirements.txt`
4. Drops into a tmux session named `sprints` running `cloud/ec2/run_sprints.sh`

`cloud/ec2/run_sprints.sh` does the real work:
1. Starts a 5-min background sync loop: `MAGeomHerd/results/` → `s3://bucket/results/`
2. Runs `bash sprint2/run_sprint2_all.sh` (~30–40 min with Priority A off; ~90 min if `SPRINT2_RUN_A=1`)
3. On Sprint 2 success, runs `bash sprint4/run_sprint4_all.sh` (~3 h)
4. Final S3 sync of results + logs
5. Writes `DONE.json` (or `ERROR.json`) sentinel to S3
6. `sudo shutdown -h now` (instance **stops**, EBS volume **survives** — run `6_teardown.sh` to terminate and stop paying for the volume)

To skip Sprint 4 (just run Sprint 2): set `RUN_SPRINT_4=0` in `cloud/config.env` before launch.

**Sprint 2 priority flags** — set `SPRINT2_RUN_A`, `SPRINT2_FAIL_FAST` in `cloud/config.env` **before** `3_launch.sh`; `3_launch.sh` substitutes them into `user_data.sh` so the EC2 tmux session exports them before `run_sprints.sh` runs Sprint 2. (`SPRINT2_RUN_A=0` skips CTZ Path A — **default** per `DATA_SHEET.md` §7; use `1` to run CTZ on the box.) `SPRINT2_FAIL_FAST=0` (default) continues B→C→D→E after one priority fails; set `1` to abort on first failure.

### Debugging a running run

```bash
# show heartbeat / current sprint stage
aws s3 cp s3://$S3_BUCKET/state/STATUS.json -

# tail the live tmux output (logs are flushed to S3 every 60 s)
aws s3 cp s3://$S3_BUCKET/logs/run_sprints.log -

# attach to the live tmux session if you need interactive access
ssh -i ~/.ssh/geomherd-runner.pem ec2-user@$(cat cloud/.last_instance_ip)
tmux attach -t sprints
```

If the run fails, the sentinel will be `ERROR.json` and the instance still stops itself after 30 minutes (giving you a window to SSH in and inspect). Re-running is just `bash cloud/laptop/3_launch.sh` again — runners are idempotent and skip completed work via existing `summary.json` checks.

## Cost estimate

| Line item | Default (`c7i.8xlarge`) | Upgrade (`c7i.8xlarge`) |
|---|---|---|
| EC2 wall-clock | ~4.5 h × $1.36/h ≈ **$6** | ~3 h × $2.72/h ≈ **$8** |
| EBS gp3 200 GB (per-month rate, prorated) | <$0.10 for the run | <$0.10 |
| S3 storage (10–20 GB) | <$0.50/month | <$0.50/month |
| Bedrock tokens (Sprint 4 S1 θ_LLM dim) | $8–25 | $8–25 |
| **Total** | **~$15–35** | **~$17–35** |

If you set `INSTANCE_TYPE=c7i.8xlarge` in `config.env`, S1 finishes faster but the per-hour rate is roughly proportional. The Bedrock spend is the same either way.

## Security notes

- The S3 bucket is private (no public access; SSE-S3 encryption at rest; versioning on so an accidental delete is recoverable).
- The EC2 instance has **no AWS access keys on disk**. It uses the instance role (`geomherd-ec2-runner`), which has only `bedrock:InvokeModel*` and S3 R/W on the specific bucket — no `ec2:*`, no `iam:*`.
- `2_sync_to_cloud.sh` strips `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN` from `.env` before upload. If those vars override the instance role on the EC2 box, calls would silently use your laptop user's credentials instead of the role — which is what we want to avoid.
- The PEM key is saved to `~/.ssh/geomherd-runner.pem` mode 400. Don't commit it. (`cloud/.gitignore` excludes `*.pem`.)
- Security group allows SSH only from your **current public IP** at setup time. If your IP changes (different network), re-run `1_setup_aws.sh` — it will detect and update the SG ingress rule.

## Cleanup (after the paper ships)

```bash
bash cloud/laptop/6_teardown.sh --full   # terminates instance AND deletes role/sg/bucket
```

Without `--full` it only terminates the instance; the bucket + role survive so the next run is faster.

**After a normal run, the instance has already shut down** (`shutdown -h now`). It appears as **stopped** in the console; you still pay for the **EBS root volume** until you terminate. Run `bash cloud/laptop/6_teardown.sh` (without `--full`) to terminate and release storage.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `1_setup_aws.sh` errors on `iam:CreateRole` | IAM user lacks `IAMFullAccess` | Attach `IAMFullAccess` temporarily, re-run, detach |
| `3_launch.sh` errors on `RunInstances` quota | Default vCPU quota is 5 in some accounts | Console → Service Quotas → EC2 → "Running On-Demand Standard… instances" → request 64 |
| EC2 user-data log shows "Access denied" pulling from S3 | Instance role not yet propagated | Wait 60 s; user-data has built-in retries |
| Sprint 2B (LLM-agent) errors with `AccessDeniedException` | Bedrock model access not enabled in us-east-1 | Console → Bedrock → Model access → request, then re-run launch |
| Cache misses in 2B (high token spend) | The 496-entry cache wasn't uploaded | Check `s3://$BUCKET/state/llm_cache.tar.gz` size; re-run `2_sync_to_cloud.sh` |
| `4_monitor` never exits on DONE; log says `ignoring stale DONE.json` and `launch≠status` | `cloud/.last_instance_id` is from an older launch while `STATUS.json` is the live box | Either delete `cloud/.last_instance_id` or overwrite it with the `instance_id` in `STATUS.json` (since 4_monitor, DONE also trusts `DONE.json` when it matches `STATUS.json`) |
| Stale DONE/ERROR notes every poll | Previous run left sentinels on S3 | Harmless while the new run’s `STATUS.json` instance differs; optional: `aws s3 rm s3://$S3_BUCKET/state/DONE.json` and same for `ERROR.json` before launch |
| `4_monitor.sh` shows STATUS but no progress for >15 min | Process hung (rare) | SSH in, `tmux attach -t sprints`, inspect; usually a Bedrock rate-limit retry storm |
| `5_pull_results.sh` overwrites local results | Expected — cloud is the source of truth for the run | Local `MAGeomHerd/results/sprint_{2,4}/` get cloud versions; Sprint 1.5c and Sprint 3 dirs are not touched (cloud script doesn't write them) |
| EC2 shows **stopped**, small ongoing charge | Shutdown preserves EBS; compute is off but disk bills ~$0.50/day at 200 GB | `bash cloud/laptop/6_teardown.sh` to terminate and delete the volume (unless you need forensics) |

## Files in this folder

```
cloud/
├── README.md                  # this file
├── config.env.example         # editable knobs (instance type, bucket suffix, RUN_SPRINT_4)
├── .gitignore
├── run_all.sh                 # convenience: setup + sync + launch in one shot
├── iam/
│   ├── ec2_trust_policy.json  # who can assume the EC2 role (= ec2.amazonaws.com)
│   └── ec2_role_policy.json   # what the EC2 role can do (Bedrock + scoped S3)
├── laptop/
│   ├── 1_setup_aws.sh
│   ├── 2_sync_to_cloud.sh
│   ├── 3_launch.sh
│   ├── 4_monitor.sh
│   ├── 5_pull_results.sh
│   └── 6_teardown.sh
└── ec2/
    ├── user_data.sh           # passed as EC2 user-data on launch
    └── run_sprints.sh         # the actual sprint orchestrator
```
