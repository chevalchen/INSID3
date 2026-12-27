#!/bin/bash
set -eu
cd "$(dirname "$0")"
EXP_ROOT="${EXP_ROOT:-/data6/chensq/UFSAM2/insid3_round1}"
PY="${PY:-/data6/chensq/miniconda3/envs/insid3/bin/python}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
export PYTHONPATH="${EXP_ROOT}/insid3_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1

# 4 safe workers: 2 on GPU0 (~5.5 GiB) + 2 on GPU1 (~5.5 GiB) alongside shared training jobs
jobs=()
for spec in \
  "0 625 $GPU0" \
  "625 1250 $GPU0" \
  "1250 1875 $GPU1" \
  "1875 2500 $GPU1"; do
    read -r lo hi gpu <<< "$spec"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u run_exp007b.py --exp-root "$EXP_ROOT" --out-dir "$PWD" --lo "$lo" --hi "$hi" >"worker_${lo}.log" 2>&1 &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done

"$PY" -u analyze.py --exp-root "$EXP_ROOT" --out-dir "$PWD"
"$PY" -u figures.py "$PWD"
