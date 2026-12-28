#!/bin/bash
set -eu
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1
export PYTHONPATH=$PYTHONPATH:$PWD/../exp010_graph_01
workers=${WORKERS:-8}
launch(){
    ids=()
    for ((i=0;i<workers;i++));do
        CUDA_VISIBLE_DEVICES=$((i%2)) "$PY" -u run_exp011.py "$1" "$i" "$workers" >p$1w$i.log 2>&1 &
        ids+=("$!")
    done
    for pid in "${ids[@]}";do wait "$pid";done
}
if [[ ${1:-} != continue ]];then
    launch 1
    "$PY" collect.py 1
    launch 2
else
    while [[ $(grep -l '^DONE' p2w?.log|wc -l) != "$workers" ]];do
        if grep -q Traceback p2w?.log;then exit 2;fi
        sleep 10
    done
fi
launch 4
"$PY" collect.py 4
"$PY" collect.py 2
launch 3
"$PY" collect.py 3
for card in 0 1;do
    if [[ -z $(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader) ]];then break;fi
done
export CUDA_VISIBLE_DEVICES=$card
echo "Benchmark GPU $card"
"$PY" -u bench_latency.py
"$PY" analyze.py
"$PY" figures.py
echo COMPLETE
