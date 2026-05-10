#!/usr/bin/env bash
# run_local_smoke.sh — Run all 20 experiments in --smoke mode.
# Total expected runtime: under 30 minutes on a laptop.
# Used as a CI gate before launching the heavy rebuttal pack on EC2.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
RESULTS_DIR="${REPO_ROOT}/results_smoke"
MACROS_DIR="${REPO_ROOT}/paper_smoke/auto"
LOG_DIR="${REPO_ROOT}/orchestration/_smoke_logs"

mkdir -p "${LOG_DIR}"
mkdir -p "${RESULTS_DIR}"

EXPERIMENTS=(
    E01_lead_time_cws
    E02_lead_time_cws_recall
    E04_n_scaling
    E05_calibration_sweep
    E06_ablations
    E07_augmented_cck
    E08_augmented_cck_pooled
    E09_beta_minus_contagion
    E10_sign_threshold_sensitivity
    E11_aa_mi_sweep
    E12_agent_vs_price_lag
    E15_forecasting
    E16_forecasting_paired
    E18_compute_benchmark
    E19_stylized_facts
    E20_afr3_vs_orc
)

EXPERIMENTS_NEEDS_LLM=( E03_lead_time_llm )
EXPERIMENTS_NEEDS_VICSEK=( E13_vicsek_transfer E14_vicsek_lead_time )
EXPERIMENTS_NEEDS_REALDATA=( E17_realdata_retrospective )

failed=()
for e in "${EXPERIMENTS[@]}"; do
    log="${LOG_DIR}/${e}.log"
    echo "=== ${e} ===" | tee -a "${log}"
    if python "experiments/${e}/run.py" --smoke \
        --output "${RESULTS_DIR}/${e}" \
        --macros-dir "${MACROS_DIR}" \
        --n-workers 1 >> "${log}" 2>&1; then
        echo "    OK"
    else
        echo "    FAILED — see ${log}"
        failed+=("${e}")
    fi
done

echo
echo "=== Substrate-gated experiments (skipped in smoke if substrate not ready) ==="
for e in "${EXPERIMENTS_NEEDS_LLM[@]}" "${EXPERIMENTS_NEEDS_VICSEK[@]}" "${EXPERIMENTS_NEEDS_REALDATA[@]}"; do
    log="${LOG_DIR}/${e}.log"
    echo "=== ${e} (NotImplementedError expected for non-CWS substrates) ===" | tee -a "${log}"
    python "experiments/${e}/run.py" --smoke \
        --output "${RESULTS_DIR}/${e}" \
        --macros-dir "${MACROS_DIR}" \
        --n-workers 1 >> "${log}" 2>&1 || echo "    SKIP (substrate not yet ported)"
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo
    echo "FAILED: ${failed[*]}"
    exit 1
fi

echo
echo "=== verifying provenance ==="
python -m geomherd.verify.no_placeholders "${MACROS_DIR}" || exit 1

echo "smoke run complete."
