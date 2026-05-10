#!/usr/bin/env bash
# verify_full_pack.sh — Sanity-check that every paper/auto/*.tex macro
# has a provenance file, and that all expected results/E**/ dirs exist.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
MACROS_DIR="${REPO_ROOT}/paper/auto"
RESULTS_DIR="${REPO_ROOT}/results"

echo "=== 1) provenance coverage ==="
python -m geomherd.verify.no_placeholders "${MACROS_DIR}" || exit 1

echo
echo "=== 2) expected results directories ==="
EXPECTED=(
    E01_lead_time_cws  E02_lead_time_cws_recall
    E04_n_scaling      E05_calibration_sweep
    E06_ablations      E07_augmented_cck
    E08_augmented_cck_pooled  E09_beta_minus_contagion
    E10_sign_threshold_sensitivity  E11_aa_mi_sweep
    E12_agent_vs_price_lag  E15_forecasting
    E16_forecasting_paired  E18_compute_benchmark
    E19_stylized_facts  E20_afr3_vs_orc
)
missing=()
for e in "${EXPECTED[@]}"; do
    if [[ ! -d "${RESULTS_DIR}/${e}" ]]; then
        missing+=("${e}")
    fi
done

if [[ ${#missing[@]} -gt 0 ]]; then
    echo "MISSING result directories:"
    printf '  - %s\n' "${missing[@]}"
    exit 1
fi

echo
echo "=== 3) data integrity tests ==="
pytest tests/data_integrity/ -q || exit 1

echo
echo "=== verify_full_pack OK ==="
