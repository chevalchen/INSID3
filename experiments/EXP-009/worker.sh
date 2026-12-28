#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1
stage=$1
rank=$2
workers=$3
export CUDA_VISIBLE_DEVICES=$((rank%2))
for f in 0 1 2 3; do
  n=2500
  if [ "$f" = 1 ];then n=959;fi
  "$PY" -u "$stage.py" --fold "$f" --out-dir . --lo $((rank*n/workers)) --hi $(((rank+1)*n/workers))
done
