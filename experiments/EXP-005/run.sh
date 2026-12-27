#!/bin/bash
# Start inside a fresh EXP_ROOT child. Set PY, PART_DATA and optionally GPU0/GPU1.
set -eu
source "$(dirname "$0")/environment.sh"
export MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1 MALLOC_ARENA_MAX=6
a=${GPU0:-0}
b=${GPU1:-1}
test -f run.py
test -d ../exp003_tree_01
test -f ../insid3_run01/full/manifest.jsonl
test -f ../area_e08b4be_01/models/insid3.py
if [[ -e counts2500.zip ]]; then
    echo "Use a fresh directory or run analyze.py on the existing archive."
    exit 1
fi
jobs=()
for block in "0 700 $b 0 8" "700 1300 $a 1 3" "1300 1900 $a 1 3" "1900 2500 $b 1 3"; do
    read -r lo hi gpu condensed threads <<< "$block"
    CUDA_VISIBLE_DEVICES=$gpu THREADS=$threads CONDENSED=$condensed "$PY" -u prepare.py "$lo" "$hi" >"features-$lo.log" 2>&1 &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
jobs=()
for block in "0 700 $b" "700 1300 $a" "1300 1900 $a" "1900 2500 $b"; do
    read -r lo hi gpu <<< "$block"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -u evaluate.py "$lo" 1 "$hi" >"eval-$lo.log" 2>&1 &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
CUDA_VISIBLE_DEVICES=$b "$PY" -u collect.py
"$PY" -u analyze.py
"$PY" -u snapshot.py
