#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1
worker(){
    export CUDA_VISIBLE_DEVICES=$1
    for fold in 0 1 2 3;do
        n=2500
        if [[ $fold = 1 ]];then n=959;fi
        "$PY" -u run_exp008.py --fold "$fold" --out-dir . --lo $((n*$2/$3)) --hi $((n*($2+1)/$3))
    done
}
if [[ $# = 3 ]]; then worker "$@"; exit;fi
for i in 2 3; do "$PY" prepare_folds.py --fold $i --out-dir .; done
worker 0 0 3 & a=$!
worker 0 1 3 & b=$!
worker 1 2 3 & c=$!
wait "$a";wait "$b";wait "$c"
"$PY" analyze.py --collect
"$PY" diagnose.py
"$PY" figures.py
