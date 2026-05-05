#!/usr/bin/env bash
# install_afr3_ablation_paired_bootstrap.sh
# -----------------------------------------------------------------------------
# Copies paired_bootstrap.json from a completed E1 output directory into the
# path expected by ``tab_ablation_summary_binding.json`` (AFR-3 row hybrid).
#
# Use this after you have a real headline E1 bundle where ORC was replaced by
# AFR-3 in the pipeline (same JSON schema as E1_v34d_cws_binary).
#
# Usage (source = directory that already contains paired_bootstrap.json):
#   bash scripts/install_afr3_ablation_paired_bootstrap.sh /path/to/E1_out
#
# Optional second arg = destination directory (default below).
#
# Default destination:
#   MAGeomHerd/results/ablations/AFR3_instead_of_ORC/paired_bootstrap.json
# -----------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

FROM="${1:?usage: $0 <E1_or_ablation_output_dir_with_paired_bootstrap.json>}"
DEST_DIR="${2:-MAGeomHerd/results/ablations/AFR3_instead_of_ORC}"
SRC="${FROM%/}/paired_bootstrap.json"
DST="${DEST_DIR%/}/paired_bootstrap.json"

if [[ ! -f "$SRC" ]]; then
  echo "ERROR: missing $SRC" >&2
  exit 1
fi

mkdir -p "$(dirname "$DST")"
cp -f "$SRC" "$DST"
echo "WROTE $DST  (from $SRC)"
