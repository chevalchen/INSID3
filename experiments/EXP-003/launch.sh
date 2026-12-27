#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)/../insid3_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
py=python
test ! -e part0
for i in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$((i%2)) "$py" -u experiment.py part$i $i --shards 6 >part$i.log 2>&1 &
done
wait
tail -n 1 part*.log
