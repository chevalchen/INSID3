#!/bin/bash
set -euo pipefail
source <(grep '^export PY=' ../exp013_em_01/run.sh)
until grep -q '^BENCH_DONE' pipeline.log; do sleep 10; done
CUDA_VISIBLE_DEVICES=0 "$PY" -u bench.py --extra
