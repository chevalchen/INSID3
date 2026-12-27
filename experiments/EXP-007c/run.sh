#!/bin/bash
set -eu
cd "$(dirname "$0")"
EXP_ROOT="${EXP_ROOT:-/data6/chensq/UFSAM2/insid3_round1}"
PY="${PY:-/data6/chensq/miniconda3/envs/insid3/bin/python}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
export PYTHONPATH="${EXP_ROOT}/insid3_deps:${EXP_ROOT}/insid3_crf${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1

# Step 1: deterministically materialize Fold 1 (959 episodes, seed=0)
"$PY" -u prepare_fold1.py --out-dir "$PWD"

# Step 2: Fold 0 full 2500 pairs (4 safe workers: 2 GPU0 + 2 GPU1, Pre-CRF + Official CRF)
jobs=()
for spec in "0 625 $GPU0" "625 1250 $GPU0" "1250 1875 $GPU1" "1875 2500 $GPU1"; do
    read -r lo hi gpu <<< "$spec"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u run_exp007c.py --fold 0 --exp-root "$EXP_ROOT" --out-dir "$PWD" --lo "$lo" --hi "$hi" >"f0_worker_${lo}.log" 2>&1 &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done

# Step 3: Fold 1 full 959 pairs (4 safe workers: 2 GPU0 + 2 GPU1, Pre-CRF + Official CRF)
jobs=()
for spec in "0 240 $GPU0" "240 480 $GPU0" "480 720 $GPU1" "720 959 $GPU1"; do
    read -r lo hi gpu <<< "$spec"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u run_exp007c.py --fold 1 --exp-root "$EXP_ROOT" --out-dir "$PWD" --lo "$lo" --hi "$hi" >"f1_worker_${lo}.log" 2>&1 &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done

# Step 4: Analyze & Plot
"$PY" -u analyze.py --exp-root "$EXP_ROOT" --out-dir "$PWD"
"$PY" -u figures.py "$PWD"
