#!/bin/bash
# In the WORKII server root, put these files in a fresh child directory.
# The full grid generation and the CRF stages support resumption.
set -eu
cd "$(dirname "$0")"
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
workers=${WORKERS:-6}
for stage in prepare evaluate axis expansion beyond; do
  pids=()
  for ((j=0;j<workers;++j)); do
    bash worker.sh "$stage" "$j" "$workers" > "$stage-$j.log" 2>&1 &
    pids+=("$!")
  done
  for p in "${pids[@]}";do wait "$p";done
done
"$PY" analyze.py --collect
"$PY" coverage.py
"$PY" cases.py
"$PY" figures.py
