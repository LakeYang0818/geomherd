#!/usr/bin/env bash
# run_ablation_sweep.sh — sequentially run all 10 P1 ablations on laptop.
#
# Resume-safe: re-running skips any ablation whose output_dir already
# contains lead_times_summary.json.
#
# Logs:
#   MAGeomHerd/results/ablations/_sweep.log      — top-level
#   MAGeomHerd/results/ablations/<id>/runner.log — per-ablation
#
# Usage (from repo root):
#   bash scripts/run_ablation_sweep.sh
#   bash scripts/run_ablation_sweep.sh --dry-run
#   bash scripts/run_ablation_sweep.sh --only A01,A04

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CONFIG_DIR="${REPO_ROOT}/MAGeomHerd/configs/ablations"
RESULTS_ROOT="${REPO_ROOT}/MAGeomHerd/results/ablations"
MANIFEST="${CONFIG_DIR}/_manifest.json"
SWEEP_LOG="${RESULTS_ROOT}/_sweep.log"
E1_DRIVER="${REPO_ROOT}/MAGeomHerd/experiments/E1_lead_time_headtohead.py"

DRY_RUN=0
ONLY_FILTER=""

while (( $# )); do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --only)    ONLY_FILTER="$2"; shift 2 ;;
        --help|-h)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *) echo "unknown arg: $1"; exit 2 ;;
    esac
done

if [[ ! -f "${MANIFEST}" ]]; then
    echo "ERROR: ablation manifest not found at ${MANIFEST}" >&2
    echo "Run scripts/generate_ablation_configs.py first." >&2
    exit 2
fi

mkdir -p "${RESULTS_ROOT}"

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[$(ts)] $*" | tee -a "${SWEEP_LOG}" >&2; }

# macOS ships Bash 3.2 — no mapfile; use read loops (Bash 3.2 +).
ABLATION_IDS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && ABLATION_IDS+=("${line}")
done < <(python3 -c "
import json
m = json.load(open(\"${MANIFEST}\"))
for a in m:
    print(a['id'])
")
ABLATION_PATHS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && ABLATION_PATHS+=("${line}")
done < <(python3 -c "
import json
m = json.load(open(\"${MANIFEST}\"))
for a in m:
    print(a['path'])
")
ABLATION_LABELS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && ABLATION_LABELS+=("${line}")
done < <(python3 -c "
import json
m = json.load(open(\"${MANIFEST}\"))
for a in m:
    print(a['label'])
")

N_TOTAL=${#ABLATION_IDS[@]}
log "Sweep starts. Total ablations: ${N_TOTAL}"
log "Repo: ${REPO_ROOT}"
log "Filter: ${ONLY_FILTER:-<none>}"
log "Dry-run: ${DRY_RUN}"

patched_detector_kind=0
if grep -q "detector_kind" "${E1_DRIVER}" 2>/dev/null; then
    patched_detector_kind=1
fi
if (( patched_detector_kind )); then
    log "Detector-kind dispatch: present — A07/A08/A09 will use CUSUM/EWMA/Kendall."
else
    log "Detector-kind wiring: NOT FOUND in E1 driver — A07/A08/A09 will fall back to z-score."
    log "  (Fix: ensure diag_geomherd_kappa_bar accepts detector_kind in E1_lead_time_headtohead.py.)"
fi

declare -a TO_RUN_IDX=()
for i in "${!ABLATION_IDS[@]}"; do
    id="${ABLATION_IDS[$i]}"
    if [[ -n "${ONLY_FILTER}" ]]; then
        if ! [[ ",${ONLY_FILTER}," == *",${id},"* ]]; then
            continue
        fi
    fi
    TO_RUN_IDX+=("$i")
done

log "Will consider ${#TO_RUN_IDX[@]} of ${N_TOTAL} ablations."

start_unix=$(date +%s)
n_run=0
n_skip=0
n_fail=0

for i in "${TO_RUN_IDX[@]}"; do
    id="${ABLATION_IDS[$i]}"
    cfg_path="${ABLATION_PATHS[$i]}"
    label="${ABLATION_LABELS[$i]}"
    out_dir="${RESULTS_ROOT}/${id}"
    sentinel="${out_dir}/lead_times_summary.json"
    runner_log="${out_dir}/runner.log"

    log "----------------------------------------------------------------"
    log "[${id}] ${label}"
    log "  config : ${cfg_path}"
    log "  out    : ${out_dir}"

    if [[ -f "${sentinel}" ]]; then
        log "  status : SKIP (already complete; sentinel present)"
        n_skip=$((n_skip + 1))
        continue
    fi

    if (( DRY_RUN )); then
        log "  status : DRY-RUN — would invoke runner"
        continue
    fi

    mkdir -p "${out_dir}"
    log "  status : RUNNING"
    set +e
    python3 -m MAGeomHerd.experiments.E1_lead_time_headtohead \
        --config "${cfg_path}" \
        > "${runner_log}" 2>&1
    rc=$?
    set -e

    if (( rc == 0 )); then
        log "  status : OK (rc=0)"
        n_run=$((n_run + 1))
    else
        log "  status : FAIL (rc=${rc}); see ${runner_log}"
        n_fail=$((n_fail + 1))
    fi

    elapsed=$(( $(date +%s) - start_unix ))
    completed=$((n_run + n_skip))
    remaining=$(( ${#TO_RUN_IDX[@]} - completed - n_fail ))
    if (( n_run > 0 )); then
        per_run=$(( elapsed / n_run ))
        eta_min=$(( remaining * per_run / 60 ))
        log "  elapsed=${elapsed}s  per-run≈${per_run}s  ETA≈${eta_min}min"
    fi
done

log "================================================================"
log "Sweep complete: run=${n_run}  skip=${n_skip}  fail=${n_fail}"
total_elapsed=$(( $(date +%s) - start_unix ))
log "Total wall time: ${total_elapsed}s"
log "================================================================"

if (( n_fail > 0 )); then
    exit 1
fi
exit 0
