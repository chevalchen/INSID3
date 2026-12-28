#!/bin/bash
# Run in a new sibling directory of exp008_adapt_01 on machine 2.
set -euo pipefail
export PY=/data6/chensq/miniconda3/envs/insid3/bin/python PYTHONPATH=$PWD/../insid3_deps:$PWD/../insid3_crf OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=-1
mkdir -p ref10/{model,frost}
for pair in jhpark-ai/FROST:frost:ff737eeab07bf2ece7f88fa706368b36bc70f142 RafaelSterzinger/adaptive-cut:model:7392eefcc7c6ecfe407c59a2406abbd6f28c5aac; do
    IFS=: read -r repo folder sha <<<"$pair"
    files="model data density"
    if [[ $folder == model ]];then files+=" threshold";fi
    for file in $files;do
        path=$folder/$file.py
        if [[ ! -s ref10/$path ]];then
            curl -fsSL "https://raw.githubusercontent.com/$repo/$sha/$path" -o ref10/$path
        fi
    done
    touch ref10/$folder/__init__.py
done
if [[ ${1:-} == bench ]];then
    for ((i=0;i<720;i++));do
        for card in 1 0;do
            if [[ -z $(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader) ]];then
                export CUDA_VISIBLE_DEVICES=$card
                echo "bench card $card" 
                "$PY" -u bench_latency.py && exit 0
                exit 1
            fi
        done
        sleep 20
    done
    exit 1
fi
for phase in 1 2;do
    ids=()
    for i in 0 1 2 3;do
        CUDA_VISIBLE_DEVICES=$((i%2)) "$PY" -u run_exp010.py "$phase" "$i" 4 >"p${phase}w$i.log" 2>&1 &
        ids+=("$!")
    done
    for pid in "${ids[@]}";do wait "$pid";done
    if [[ $phase == 1 ]];then "$PY" analyze.py --select;fi
done
bash run.sh bench
"$PY" check_solver.py
"$PY" analyze.py --collect
"$PY" figures.py
