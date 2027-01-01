#!/bin/bash
set -euo pipefail
source <(grep '^export PY=' ../exp013_em_01/run.sh)
mkdir -p results figures
for phase in 1 2; do
    mkdir -p p$phase
    mkdir locks$phase
    ids=()
    i=0
    for g in ${CARDS:-1 0 1 0 1 0}; do
        CUDA_VISIBLE_DEVICES=$g "$PY" -u run14.py "$phase" >p${phase}w$i.log 2>&1 &
        ids+=("$!")
        i=$((i+1))
    done
    for pid in "${ids[@]}";do wait "$pid";done
    "$PY" -u merge.py "$phase"
done
CUDA_VISIBLE_DEVICES=0 "$PY" -u bench.py
"$PY" -u analyze14.py
CUDA_VISIBLE_DEVICES=0 "$PY" -u plot14.py
echo COMPLETE
