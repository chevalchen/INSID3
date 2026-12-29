#!/bin/bash
set -euo pipefail
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1
if [[ ${1:-} != continue ]];then
    CUDA_VISIBLE_DEVICES=1 "$PY" validate.py >validate.log
fi
for phase in 1 2;do
    if [[ $phase == 1 && ${1:-} == continue ]];then
        until [[ $(grep -l '^DONE' p1w?.log|wc -l) == 6 ]];do
            if grep -q Traceback p1w?.log;then exit 2;fi
            sleep 10
        done
    else
        if [[ -d locks$phase ]];then mv locks$phase locks$phase.$(date +%s);fi
        ids=();i=0
        for g in ${CARDS:-1 1 1 1 0 0};do
            CUDA_VISIBLE_DEVICES=$g "$PY" -u run_exp013.py $phase $i >p${phase}w$i.log 2>&1 &
            ids+=("$!");i=$((i+1))
        done
        for pid in "${ids[@]}";do wait "$pid";done
    fi
    "$PY" -u collect.py "$phase"
done
for g in 1 0;do
    if [[ -z $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader) ]];then break;fi
done
export CUDA_VISIBLE_DEVICES=$g
echo "Benchmark GPU $g"
"$PY" -u bench_latency.py
"$PY" analyze.py
"$PY" figures.py
echo COMPLETE
