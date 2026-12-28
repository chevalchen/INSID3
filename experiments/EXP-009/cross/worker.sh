#!/bin/bash
set -eu
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1 CUDA_VISIBLE_DEVICES=$(($1%2))
exec "$PY" -u run.py "$1" "$2"
