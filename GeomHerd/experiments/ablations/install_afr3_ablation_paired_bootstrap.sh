#!/usr/bin/env bash
# install_afr3_ablation_paired_bootstrap.sh
# -----------------------------------------------------------------------------
# Copies paired_bootstrap.json from a completed E1 output directory into the
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

FROM="${1:?usage: $0 <E1_or_ablation_output_dir_with_paired_bootstrap.json>}"
DEST_DIR="${2:-GeomHerd/results/ablations/AFR3_instead_of_ORC}"
SRC="${FROM%/}/paired_bootstrap.json"
DST="${DEST_DIR%/}/paired_bootstrap.json"

if [[ ! -f "$SRC" ]]; then
  echo "ERROR: missing $SRC" >&2
  exit 1
fi

mkdir -p "$(dirname "$DST")"
cp -f "$SRC" "$DST"
echo "WROTE $DST  (from $SRC)"
