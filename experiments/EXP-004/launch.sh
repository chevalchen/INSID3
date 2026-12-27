#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)/../insid3_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=1
exec python -u extract.py
