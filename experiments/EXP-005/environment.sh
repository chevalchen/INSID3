#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$(pwd)/../insid3_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PART_DATA=${PART_DATA:-"$(pwd)/../datasets"}
export PY=${PY:-python}
