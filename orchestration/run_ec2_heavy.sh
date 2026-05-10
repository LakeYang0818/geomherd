#!/usr/bin/env bash
# run_ec2_heavy.sh — Full rebuttal pack on EC2.
# Expected runtime: 1.5-5 days end-to-end on c7i.metal-48xl.
# Recommend `screen` or `tmux` -- this script will hold its terminal.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
RESULTS_DIR="${REPO_ROOT}/results"
MACROS_DIR="${REPO_ROOT}/paper/auto"
LOG_DIR="${REPO_ROOT}/orchestration/_heavy_logs"

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}" "${MACROS_DIR}"

N_WORKERS="${N_WORKERS:-128}"

# Phase 1: trace-cache-warm experiments (read from E01 cache when available)
PHASE_ONE=(
    E01_lead_time_cws
    E02_lead_time_cws_recall
    E07_augmented_cck
    E08_augmented_cck_pooled
    E09_beta_minus_contagion
    E10_sign_threshold_sensitivity
    E11_aa_mi_sweep
    E12_agent_vs_price_lag
    E20_afr3_vs_orc
)

# Phase 2: heavy independent runs
PHASE_TWO=(
    E04_n_scaling
    E05_calibration_sweep
    E06_ablations
    E13_vicsek_transfer
    E14_vicsek_lead_time
    E18_compute_benchmark
    E19_stylized_facts
)

# Phase 3: cache-dependent (LLM, real data, forecasting)
PHASE_THREE=(
    E03_lead_time_llm
    E15_forecasting
    E16_forecasting_paired
    E17_realdata_retrospective
)

run_phase() {
    local phase_name="$1"; shift
    local experiments=("$@")
    echo "==========================================="
    echo "Phase: ${phase_name}"
    echo "==========================================="
    for e in "${experiments[@]}"; do
        log="${LOG_DIR}/${e}.log"
        echo "=== ${e} (start: $(date -u +%FT%TZ)) ===" | tee -a "${log}"
        if python "experiments/${e}/run.py" \
            --output "${RESULTS_DIR}/${e}" \
            --macros-dir "${MACROS_DIR}" \
            --n-workers "${N_WORKERS}" >> "${log}" 2>&1; then
            echo "    OK ($(date -u +%FT%TZ))"
        else
            echo "    FAILED — continuing with remaining experiments. See ${log}"
        fi
    done
}

run_phase "1: trace-cache-warm" "${PHASE_ONE[@]}"
run_phase "2: heavy independent" "${PHASE_TWO[@]}"
run_phase "3: cache-dependent" "${PHASE_THREE[@]}"

echo
echo "==========================================="
echo "Final verification"
echo "==========================================="
python -m geomherd.verify.no_placeholders "${MACROS_DIR}"
echo "heavy rebuttal pack complete."
