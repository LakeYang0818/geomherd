#!/usr/bin/env bash
# End-to-end driver: install, pytest, experiments E01–E20, data checks. Override via QUICK, N_WORKERS, SKIP_INSTALL, SKIP_TESTS, SKIP_EXPERIMENTS, SKIP_VERIFY, ONLY.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python3}"
QUICK="${QUICK:-1}"
N_WORKERS="${N_WORKERS:-}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
SKIP_TESTS="${SKIP_TESTS:-0}"
SKIP_EXPERIMENTS="${SKIP_EXPERIMENTS:-0}"
SKIP_VERIFY="${SKIP_VERIFY:-0}"
ONLY="${ONLY:-}"

ALL_EXPERIMENTS=(
    E01_lead_time_cws
    E02_lead_time_cws_recall
    E03_lead_time_llm
    E04_n_scaling
    E05_calibration_sweep
    E06_ablations
    E07_augmented_cck
    E08_augmented_cck_pooled
    E09_beta_minus_contagion
    E10_sign_threshold_sensitivity
    E11_aa_mi_sweep
    E12_agent_vs_price_lag
    E13_vicsek_transfer
    E14_vicsek_lead_time
    E15_forecasting
    E16_forecasting_paired
    E17_realdata_retrospective
    E18_compute_benchmark
    E19_stylized_facts
    E20_afr3_vs_orc
)

banner() { printf '\n=== %s ===\n' "$*"; }

if [[ "${SKIP_INSTALL}" != "1" ]]; then
    banner "1) install GeomHerd (editable + dev + figures extras)"
    "${PYTHON}" -m pip install -U pip
    "${PYTHON}" -m pip install -e ".[dev,figures]"
fi

if [[ "${SKIP_TESTS}" != "1" ]]; then
    banner "2) pytest (unit + integration + data integrity)"
    "${PYTHON}" -m pytest tests -q
fi

if [[ "${SKIP_EXPERIMENTS}" != "1" ]]; then
    banner "3) run experiments (QUICK=${QUICK})"

    EXPERIMENTS_TO_RUN=()
    if [[ -n "${ONLY}" ]]; then
        for token in ${ONLY}; do
            for full in "${ALL_EXPERIMENTS[@]}"; do
                if [[ "${full}" == "${token}"* ]]; then
                    EXPERIMENTS_TO_RUN+=("${full}")
                fi
            done
        done
        if [[ ${#EXPERIMENTS_TO_RUN[@]} -eq 0 ]]; then
            echo "run.sh: ONLY='${ONLY}' did not match any experiment in:" >&2
            printf '  %s\n' "${ALL_EXPERIMENTS[@]}" >&2
            exit 1
        fi
    else
        EXPERIMENTS_TO_RUN=("${ALL_EXPERIMENTS[@]}")
    fi

    SMOKE_FLAG=()
    [[ "${QUICK}" == "1" ]] && SMOKE_FLAG=(--smoke)

    WORKERS_FLAG=()
    [[ -n "${N_WORKERS}" ]] && WORKERS_FLAG=(--n-workers "${N_WORKERS}")

    for exp in "${EXPERIMENTS_TO_RUN[@]}"; do
        banner "  >>> ${exp}"
        "${PYTHON}" experiments/"${exp}"/run.py \
            ${SMOKE_FLAG[@]+"${SMOKE_FLAG[@]}"} \
            ${WORKERS_FLAG[@]+"${WORKERS_FLAG[@]}"}
    done
fi

if [[ "${SKIP_VERIFY}" != "1" ]]; then
    banner "4) verify provenance + data integrity"
    "${PYTHON}" -m geomherd.verify.no_placeholders paper/auto || {
        echo "verify: paper/auto missing provenance sidecars (rerun experiments to regenerate)" >&2
        exit 1
    }
    "${PYTHON}" -m pytest tests/data_integrity -q
fi

banner "run.sh: done."
