#!/bin/bash
set -euo pipefail
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1
# Use a clean job directory alongside exp010_graph_01 and exp011_cycle_01.
if [[ ${1:-} != continue ]];then
    for f in 0 1 2 3;do "$PY" siblings.py "$f" >s$f.log 2>&1 & done
    wait
fi
for phase in 1 2;do
    if [[ $phase == 1 && ${1:-} == continue ]];then
        while [[ $(grep -l '^DONE' p1w?.log|wc -l) != 6 ]];do
            if grep -q Traceback p1w?.log s?.log;then exit 2;fi
            sleep 10
        done
    else
        # Reset only the claim directory by assigning a fresh generation.
        if [[ -d locks$phase ]];then mv locks$phase locks$phase.$(date +%s);fi
        ids=();i=0
        for g in ${CARDS:-1 1 1 1 0 0};do
            CUDA_VISIBLE_DEVICES=$g "$PY" -u run_exp012.py $phase $i 6 >p${phase}w$i.log 2>&1 &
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
bash gate_check.sh
"$PY" figures.py
echo COMPLETE
