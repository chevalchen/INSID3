#!/bin/bash
set -euo pipefail
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1
for g in 0 1;do
    CUDA_VISIBLE_DEVICES=$g "$PY" -u gate_check.py "$g" >gate$g.log 2>&1 &
    ids[$g]=$!
done
for p in "${ids[@]}";do wait "$p";done
"$PY" -u gate_check.py collect
