#!/usr/bin/env bash
# migrate_legacy_results.sh — relocate existing results/ contents into the
# new experiment-named layout without losing data.
#
# Usage:
#   bash migrate_legacy_results.sh --dry-run                  preview only
#   bash migrate_legacy_results.sh --commit                   actually move
#   bash migrate_legacy_results.sh --symlink                  symlink instead
#   bash migrate_legacy_results.sh --commit --backup BAR.tgz  tarball before move
#
# Exit codes:
#   0  success
#   1  invalid arguments
#   2  source not found
#   3  destination exists and would be overwritten
#   4  backup failed

set -euo pipefail

MODE="dry-run"
BACKUP_TARGET=""
REPO_ROOT="${REPO_ROOT:-$(pwd)}"
# After the v34d refactor, the legacy `GeomHerd/` package was archived to
# `archive/legacy_GeomHerd/`. We default the SRC_* roots to that location,
# but fall back to the original `GeomHerd/` path for repos that have not yet
# been archived. Either default can be overridden via env vars.
LEGACY_BASE_DEFAULT="${REPO_ROOT}/archive/legacy_GeomHerd"
if [[ ! -d "${LEGACY_BASE_DEFAULT}" && -d "${REPO_ROOT}/GeomHerd" ]]; then
    LEGACY_BASE_DEFAULT="${REPO_ROOT}/GeomHerd"
fi
LEGACY_BASE="${LEGACY_BASE:-${LEGACY_BASE_DEFAULT}}"
SRC_RESULTS="${SRC_RESULTS:-${LEGACY_BASE}/results}"
SRC_CACHE="${SRC_CACHE:-${LEGACY_BASE}/cache}"
SRC_DATA="${SRC_DATA:-${LEGACY_BASE}/data}"
DST_RESULTS="${DST_RESULTS:-${REPO_ROOT}/results}"
DST_ARCHIVE="${DST_ARCHIVE:-${REPO_ROOT}/archive}"
DST_CACHE="${DST_CACHE:-${REPO_ROOT}/cache}"
DST_DATA="${DST_DATA:-${REPO_ROOT}/data}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) MODE="dry-run"; shift ;;
        --commit) MODE="commit"; shift ;;
        --symlink) MODE="symlink"; shift ;;
        --backup) BACKUP_TARGET="$2"; shift 2 ;;
        --repo-root) REPO_ROOT="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

log() { printf "[migrate] %s\n" "$*"; }

run_cmd() {
    if [[ "${MODE}" == "dry-run" ]]; then
        printf "  DRY: %s\n" "$*"
    else
        eval "$@"
    fi
}

move_or_symlink() {
    local src="$1"
    local dst="$2"
    if [[ ! -e "${src}" ]]; then
        log "  skip (source missing): ${src}"
        return 0
    fi
    if [[ -e "${dst}" ]]; then
        log "  skip (dest exists): ${dst}"
        return 0
    fi
    local dst_parent
    dst_parent="$(dirname "${dst}")"
    run_cmd "mkdir -p '${dst_parent}'"
    case "${MODE}" in
        symlink)
            run_cmd "ln -s '${src}' '${dst}'"
            ;;
        commit|dry-run)
            run_cmd "mv '${src}' '${dst}'"
            ;;
    esac
}

if [[ ! -d "${SRC_RESULTS}" ]]; then
    log "ERROR: legacy results directory not found at ${SRC_RESULTS}"
    log "       set REPO_ROOT (or LEGACY_BASE / SRC_RESULTS) to point at the"
    log "       archived layout, e.g. archive/legacy_GeomHerd/results/"
    exit 2
fi

log "mode=${MODE}"
log "REPO_ROOT=${REPO_ROOT}"
log "SRC=${SRC_RESULTS}"
log "DST=${DST_RESULTS}"

if [[ -n "${BACKUP_TARGET}" ]]; then
    BACKUP_PATHS=()
    [[ -d "${SRC_RESULTS}" ]] && BACKUP_PATHS+=("${SRC_RESULTS}")
    [[ -d "${SRC_CACHE}" ]]   && BACKUP_PATHS+=("${SRC_CACHE}")
    [[ -d "${SRC_DATA}" ]]    && BACKUP_PATHS+=("${SRC_DATA}")
    if [[ "${MODE}" == "dry-run" ]]; then
        log "  DRY: tar -czf '${BACKUP_TARGET}' ${BACKUP_PATHS[*]}"
    else
        log "creating backup tarball at ${BACKUP_TARGET}"
        tar -czf "${BACKUP_TARGET}" "${BACKUP_PATHS[@]}" || {
            log "ERROR: backup failed"; exit 4;
        }
        log "  backup ok: $(du -h "${BACKUP_TARGET}" | cut -f1)"
    fi
fi

run_cmd "mkdir -p '${DST_RESULTS}' '${DST_ARCHIVE}/results' '${DST_ARCHIVE}/logs' '${DST_ARCHIVE}/scratch'"

log "=== E01 lead-time CWS (precision-oriented) ==="
move_or_symlink "${SRC_RESULTS}/E1_v34d_cws_binary" \
                "${DST_RESULTS}/E01_lead_time_cws"

log "=== E03 lead-time LLM ==="
move_or_symlink "${SRC_RESULTS}/sprint_2/v35_llm_agent" \
                "${DST_RESULTS}/E03_lead_time_llm"

log "=== E04 N-scaling ==="
run_cmd "mkdir -p '${DST_RESULTS}/E04_n_scaling'"
move_or_symlink "${SRC_RESULTS}/E2_n_scaling_N66"      "${DST_RESULTS}/E04_n_scaling/N066"
move_or_symlink "${SRC_RESULTS}/E2_n_scaling_N200"     "${DST_RESULTS}/E04_n_scaling/N200"
move_or_symlink "${SRC_RESULTS}/E2_n_scaling_N500"     "${DST_RESULTS}/E04_n_scaling/N500"
move_or_symlink "${SRC_RESULTS}/E2_n_scaling_knn_N66"  "${DST_RESULTS}/E04_n_scaling/knn_N066"
move_or_symlink "${SRC_RESULTS}/E2_n_scaling_knn_N200" "${DST_RESULTS}/E04_n_scaling/knn_N200"
move_or_symlink "${SRC_RESULTS}/E2_n_scaling_knn_N500" "${DST_RESULTS}/E04_n_scaling/knn_N500"

log "=== E05 calibration sweep ==="
run_cmd "mkdir -p '${DST_RESULTS}/E05_calibration_sweep/cws'"
for d in "${SRC_RESULTS}"/E1_v34c_cws_scale2_calib_*; do
    [[ -d "$d" ]] || continue
    name="$(basename "$d" | sed 's/^E1_v34c_cws_scale2_calib_//')"
    move_or_symlink "$d" "${DST_RESULTS}/E05_calibration_sweep/cws/${name}"
done
move_or_symlink "${SRC_RESULTS}/v34d_calibration_sweep" \
                "${DST_RESULTS}/E05_calibration_sweep/cws_v34d"

log "=== E06 ablations ==="
run_cmd "mkdir -p '${DST_RESULTS}/E06_ablations'"
declare -A ABLATION_MAP=(
    [A01_cosine_edge]="cosine_edge_weight"
    [A02_window_50]="window_50"
    [A03_window_200]="window_200"
    [A04_sinkhorn]="sinkhorn_w1"
    [A05_no_sign_decomp]="no_sign_decomposition"
    [A06_zscore]="detector_zscore"
    [A07_cusum]="detector_cusum_baseline"
    [A08_ewma]="detector_ewma"
    [A09_slope_only]="detector_kendall_only"
    [A10_no_tau_sing]="triplet_no_tau_sing"
)
for legacy in "${!ABLATION_MAP[@]}"; do
    new="${ABLATION_MAP[$legacy]}"
    move_or_symlink "${SRC_RESULTS}/ablations/${legacy}" \
                    "${DST_RESULTS}/E06_ablations/${new}"
done
move_or_symlink "${SRC_RESULTS}/ablations/_logs_20260504_032207" \
                "${DST_ARCHIVE}/logs/ablations_20260504_032207"
move_or_symlink "${SRC_RESULTS}/ablations/_logs_20260504_173312" \
                "${DST_ARCHIVE}/logs/ablations_20260504_173312"
move_or_symlink "${SRC_RESULTS}/ablations/_sweep.log" \
                "${DST_ARCHIVE}/logs/ablations_sweep.log"
move_or_symlink "${SRC_RESULTS}/ablations/nohup_sweep.out" \
                "${DST_ARCHIVE}/logs/ablations_nohup.out"

log "=== E07 augmented CCK ==="
move_or_symlink "${SRC_RESULTS}/v34d_aug_cck" \
                "${DST_RESULTS}/E07_augmented_cck"
run_cmd "mkdir -p '${DST_RESULTS}/E07_augmented_cck/per_seed'"
move_or_symlink "${SRC_RESULTS}/sprint_3/T2_4_cck_regression" \
                "${DST_RESULTS}/E07_augmented_cck/per_seed_legacy"
move_or_symlink "${SRC_RESULTS}/v34d_kappa_pos_mean_diag" \
                "${DST_RESULTS}/E07_augmented_cck/kappa_pos_mean_diag"

log "=== E09 beta-minus contagion ==="
move_or_symlink "${SRC_RESULTS}/v34d_beta_minus" \
                "${DST_RESULTS}/E09_beta_minus_contagion"

log "=== E13 Vicsek transfer ==="
move_or_symlink "${SRC_RESULTS}/sprint_2/v35_vicsek" \
                "${DST_RESULTS}/E13_vicsek_transfer"
move_or_symlink "${SRC_RESULTS}/sprint_2/v35_vicsek_rescore" \
                "${DST_RESULTS}/E13_vicsek_transfer/rescore"

log "=== E15 forecasting ==="
move_or_symlink "${SRC_RESULTS}/E3" \
                "${DST_RESULTS}/E15_forecasting"
move_or_symlink "${SRC_RESULTS}/sprint_3/T2_3_veff_bic" \
                "${DST_RESULTS}/E15_forecasting/veff_bic"
move_or_symlink "${SRC_RESULTS}/sprint_3/T3_2_veff_baselines" \
                "${DST_RESULTS}/E15_forecasting/veff_baselines"

log "=== E17 real-data 13F retrospective ==="
move_or_symlink "${SRC_RESULTS}/sprint_2/v35_realdata" \
                "${DST_RESULTS}/E17_realdata_retrospective"

log "=== E20 AFR-3 vs ORC ==="
move_or_symlink "${SRC_RESULTS}/sprint_3/T3_5_afr3_vs_orc" \
                "${DST_RESULTS}/E20_afr3_vs_orc"

log "=== archive: legacy CWS scale runs (not the headline) ==="
move_or_symlink "${SRC_RESULTS}/E1_v34c_cws_scale2" \
                "${DST_ARCHIVE}/results/legacy_E1_v34c_cws_scale2"
move_or_symlink "${SRC_RESULTS}/E1_v34d_cws_binary_local_smoke" \
                "${DST_ARCHIVE}/results/legacy_E1_v34d_cws_binary_local_smoke"

log "=== archive: legacy sprint artifacts ==="
move_or_symlink "${SRC_RESULTS}/sprint_2/v35_ctz_path_a" \
                "${DST_ARCHIVE}/results/legacy_ctz_path_a"
move_or_symlink "${SRC_RESULTS}/sprint_2/cross_substrate_summary.json" \
                "${DST_ARCHIVE}/results/cross_substrate_summary.json"
move_or_symlink "${SRC_RESULTS}/sprint_2/cross_substrate_table.tex" \
                "${DST_ARCHIVE}/results/cross_substrate_table.tex"
move_or_symlink "${SRC_RESULTS}/sprint_2/data_md_patch.md" \
                "${DST_ARCHIVE}/results/data_md_patch.md"
move_or_symlink "${SRC_RESULTS}/sprint_2/main_tex_macros_patch.tex" \
                "${DST_ARCHIVE}/results/main_tex_macros_patch.tex"
move_or_symlink "${SRC_RESULTS}/sprint_2/run.json" \
                "${DST_ARCHIVE}/results/sprint_2_run.json"
move_or_symlink "${SRC_RESULTS}/sprint_2/sprint2_decision.json" \
                "${DST_ARCHIVE}/results/sprint_2_decision.json"
move_or_symlink "${SRC_RESULTS}/sprint_2" "${DST_ARCHIVE}/results/sprint_2_residual"
move_or_symlink "${SRC_RESULTS}/sprint_3" "${DST_ARCHIVE}/results/sprint_3_residual"
move_or_symlink "${SRC_RESULTS}/sprint_1_5" "${DST_ARCHIVE}/results/sprint_1_5"
move_or_symlink "${SRC_RESULTS}/v34d_scheffer" "${DST_ARCHIVE}/results/v34d_scheffer"

log "=== archive: log dirs and scratch ==="
for d in "${SRC_RESULTS}"/_n_scaling_logs_* "${SRC_RESULTS}"/cloud_logs \
         "${SRC_RESULTS}"/_smoke_* "${SRC_RESULTS}"/calib_kbar; do
    [[ -e "$d" ]] || continue
    name="$(basename "$d")"
    move_or_symlink "$d" "${DST_ARCHIVE}/logs/${name}"
done

log "=== cache (preserve in place, just relocate) ==="
move_or_symlink "${SRC_CACHE}" "${DST_CACHE}"

log "=== data (preserve in place, just relocate) ==="
move_or_symlink "${SRC_DATA}" "${DST_DATA}"

log "=== mark-up: leftover GeomHerd/results entries ==="
if [[ "${MODE}" != "dry-run" ]] && [[ -d "${SRC_RESULTS}" ]]; then
    leftover=$(find "${SRC_RESULTS}" -maxdepth 1 -mindepth 1 2>/dev/null | wc -l || echo 0)
    if [[ "${leftover}" -gt 0 ]]; then
        log "  WARNING: ${leftover} entries remain in ${SRC_RESULTS}; review and decide."
        find "${SRC_RESULTS}" -maxdepth 1 -mindepth 1 | head -20
    fi
fi

log "done."
log ""
log "next steps:"
log "  1. inspect ${DST_RESULTS}/ and ${DST_ARCHIVE}/"
log "  2. run: bash orchestration/verify_full_pack.sh    (after Turn 2 of refactor)"
log "  3. when satisfied:"
log "     git rm -r '${LEGACY_BASE}/results' '${LEGACY_BASE}/cache' '${LEGACY_BASE}/data' 2>/dev/null || true"
log "     git add results archive cache data"
