#!/usr/bin/env bash
# Bring what must survive from the old repository into this clean one.
#
#   bash MIGRATE.sh /path/to/old/repo [--with-cache]   # fresh folder: copy from old
#   bash MIGRATE.sh .                                  # in place: files already here
#
# Run from the root of the rb1 repository. In both modes it then:
#   * removes the duplicated results_submission_2026-07/results/ tree, but only
#     if every folder in it is identical to its top-level twin;
#   * marks every frozen-results folder FROZEN;
#   * recovers the experiment configs the old repo deleted into configs_legacy/
#     (reference only) and restores E17's, which rb1 does not generate;
#   * commits.
#
# It never deletes or overwrites anything it copies: an existing target is left
# alone and reported. (The first version removed the target before copying, so
# pointing it at its own folder deleted data/. Recover with: git restore data)
set -euo pipefail

OLD_ARG="${1:?usage: bash MIGRATE.sh /path/to/old/repo [--with-cache]   or   bash MIGRATE.sh .}"
WITH_CACHE="${2:-}"
NEW="$(pwd -P)"
OLD="$(cd "$OLD_ARG" && pwd -P)"
[ -f "$NEW/prereg/rb1.json" ] || { echo "run this from the rb1 repo root"; exit 1; }
[ -d "$OLD/geomherd" ] || { echo "$OLD does not look like a GeomHerd repo"; exit 1; }

if [ "$OLD" = "$NEW" ]; then
  MODE=inplace
  echo "== in-place mode: nothing to copy"
else
  MODE=copy
  echo "== copying from $OLD"
  copy() {
    if [ ! -e "$OLD/$1" ]; then echo "  skip $1 (absent in old repo)"; return; fi
    if [ -e "$NEW/$1" ]; then echo "  keep $1 (already here; not overwritten)"; return; fi
    cp -R "$OLD/$1" "$NEW/$1"
    find "$NEW/$1" \( -name '__pycache__' -o -name '._*' -o -name '.DS_Store' \) \
         -prune -exec rm -rf {} + 2>/dev/null || true
    echo "  copied $1"
  }
  copy data
  copy results_submission_2026-07
  copy figures
  if [ "$WITH_CACHE" = "--with-cache" ]; then copy cache; fi
fi

FR="$NEW/results_submission_2026-07"
if [ -d "$FR/results" ]; then
  same=1
  for d in "$FR/results"/*/; do
    n="$(basename "$d")"
    if [ ! -d "$FR/$n" ] || ! diff -rq -x FROZEN -x '._*' "$d" "$FR/$n" >/dev/null 2>&1; then
      same=0; echo "  results/$n has no identical top-level twin: keeping the nested tree"
    fi
  done
  if [ "$same" = 1 ]; then
    for f in "$FR/results"/*; do
      if [ -f "$f" ] && [ ! -e "$FR/$(basename "$f")" ]; then cp "$f" "$FR/"; fi
    done
    rm -rf "$FR/results"
    echo "  removed the duplicate results_submission_2026-07/results/"
  fi
fi
if [ -d "$FR" ]; then
  for d in "$FR"/*/; do [ -f "$d/FROZEN" ] || echo "frozen by MIGRATE.sh" > "$d/FROZEN"; done
  find "$FR" -name '._*' -delete 2>/dev/null || true
fi

echo "== recovering the configs the old repo deleted"
DEL="$(git -C "$OLD" log --diff-filter=D -1 --format=%H -- experiments/E01_lead_time_cws/config.yaml 2>/dev/null || true)"
if [ -n "$DEL" ]; then
  for p in $(git -C "$OLD" ls-tree -r --name-only "$DEL~1" -- experiments | grep '/config.yaml$'); do
    e="$(basename "$(dirname "$p")")"
    mkdir -p "$NEW/configs_legacy/$e"
    git -C "$OLD" show "$DEL~1:$p" > "$NEW/configs_legacy/$e/config.yaml"
  done
  echo "  configs as of ${DEL:0:7}~1 -> configs_legacy/ (reference only)"
  E17="$NEW/experiments/E17_realdata_retrospective/config.yaml"
  if [ -f "$NEW/configs_legacy/E17_realdata_retrospective/config.yaml" ] && [ ! -f "$E17" ]; then
    cp "$NEW/configs_legacy/E17_realdata_retrospective/config.yaml" "$E17"
    echo "  restored experiments/E17_realdata_retrospective/config.yaml"
  fi
else
  echo "  no deletion commit found; nothing to recover"
fi

echo "== git"
[ -d "$NEW/.git" ] || git init -q
if [ "$MODE" = inplace ]; then
  # Stop tracking what the new .gitignore excludes. Files stay on disk.
  git rm -r --cached -q --ignore-unmatch cache results auto all_python_code.txt \
      GeomHerd_AAAI27_Rebuttal_Workbook.docx >/dev/null 2>&1 || true
  echo "  untracked cache/ results/ auto/ and scratch files (still on disk)"
fi
git add -A
if git commit -qm "geomherd rb1: clean repository"; then
  git log --oneline -1
else
  echo "  nothing to commit"
fi
echo
echo "next:"
echo "  pip install -e '.[fast,dev]'"
echo "  python scripts/selftest.py"
echo "  python scripts/rebuild_rb1.py --lock && git add prereg/rb1.lock && git commit -m 'lock rb1'"
echo "  python scripts/rebuild_rb1.py --dry-run"
echo "  python scripts/rebuild_rb1.py --workers 8"
