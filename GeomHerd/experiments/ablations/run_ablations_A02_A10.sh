#!/usr/bin/env bash
# run_ablations_A02_A10.sh
# -----------------------------------------------------------------------------
# Runs the seven outstanding ablations A02-A10 in sequence (A01 cosine-edge is

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

CONFIG_DIR="GeomHerd/configs/ablations"
RESULTS_DIR="GeomHerd/results/ablations"
LOG_ROOT="$RESULTS_DIR/_logs_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_ROOT"

DEFAULT_ABLATIONS=(
    A06_zscore
    A07_cusum
    A08_ewma
    A09_slope_only
    A02_window_50
    A03_window_200
    A04_sinkhorn
    A05_no_sign_decomp
    A10_no_tau_sing
)

if [[ $# -gt 0 ]]; then
    ABLATIONS=("$@")
else
    ABLATIONS=("${DEFAULT_ABLATIONS[@]}")
fi

DRY_RUN="${ABLATION_DRY_RUN:-0}"

needed_files=(
    diagnostics_health.json
    lead_times_summary.json
    paired_bootstrap.json
    delta_agent_vs_corr.json
    per_trajectory.csv
    extended_metrics_panel.json
)

is_complete() {
    local d="$1"
    for f in "${needed_files[@]}"; do
        [[ -s "$d/$f" ]] || return 1
    done
    return 0
}

run_one() {
    local cell="$1"
    local cfg="$CONFIG_DIR/${cell}.yaml"
    local out="$RESULTS_DIR/${cell}"
    local log="$LOG_ROOT/${cell}.log"

    if [[ ! -f "$cfg" ]]; then
        echo "[SKIP] $cell: config not found at $cfg" | tee -a "$log"
        return 1
    fi

    if is_complete "$out"; then
        echo "[OK]   $cell: already complete at $out" | tee -a "$log"
        return 0
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY]  $cell: would run with config $cfg, output $out"
        return 0
    fi

    echo "[RUN]  $cell: $(date)" | tee -a "$log"
    mkdir -p "$out"

    if ! PYTHONUNBUFFERED=1 python3 -u -m GeomHerd.experiments.e1.E1_lead_time_headtohead \
            --config "$cfg" \
            --out-dir "$out" \
            >>"$log" 2>&1; then
        echo "[FAIL] $cell at $(date) — see $log" | tee -a "$log"
        return 2
    fi

    if ! is_complete "$out"; then
        echo "[INCOMPLETE] $cell: missing output files" | tee -a "$log"
        ls -la "$out" >> "$log"
        return 3
    fi

    echo "[DONE] $cell at $(date)" | tee -a "$log"
    return 0
}

echo "Ablation sweep starting: ${#ABLATIONS[@]} cells"
echo "Logs at: $LOG_ROOT"
echo ""

failures=()
for cell in "${ABLATIONS[@]}"; do
    if ! run_one "$cell"; then
        failures+=("$cell")
        echo ""
        echo "WARNING: $cell failed; continuing with the rest." | tee -a "$LOG_ROOT/_summary.log"
        echo ""
    fi
done

echo ""
echo "===== sweep summary ====="
total=${#ABLATIONS[@]}
fail_n=${#failures[@]}
ok_n=$((total - fail_n))
echo "  ok:   $ok_n / $total"
echo "  fail: $fail_n / $total"
if [[ $fail_n -gt 0 ]]; then
    echo "  failed cells: ${failures[*]}"
fi

if [[ -f "GeomHerd/paper_assets/tables/build_ablation_table.py" ]] && [[ $fail_n -eq 0 ]]; then
    echo ""
    echo "Building ablation table..."
    HEADLINE_DIR="${HEADLINE_DIR:-GeomHerd/results/E1_v34d_cws_binary}"
    MANIFEST="${ABLATION_MANIFEST:-GeomHerd/configs/ablations/_manifest.json}"
    if [[ -f "$HEADLINE_DIR/extended_metrics_panel.json" ]] && [[ -f "$MANIFEST" ]]; then
        python GeomHerd/paper_assets/tables/build_ablation_table.py \
            --headline-dir "$HEADLINE_DIR" \
            --ablations-root "$RESULTS_DIR" \
            --manifest "$MANIFEST" \
            --out-file paper/auto/ablation_table.tex \
            | tee -a "$LOG_ROOT/_aggregate.log"
    else
        echo "SKIP build_ablation_table.py: need $HEADLINE_DIR/extended_metrics_panel.json and $MANIFEST" \
            | tee -a "$LOG_ROOT/_aggregate.log"
    fi
fi

exit $fail_n
