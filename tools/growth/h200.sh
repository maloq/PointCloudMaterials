#!/usr/bin/env bash
# Run from the isolated growth_v1 directory. One worker per authorized device.
set -euo pipefail
export PATH="/root/wildfires-h200-env/bin:$PATH" PYTHONPATH=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled WANDB_DISABLED=true
export FIBWM_MIXED=0 FIBWM_CUDA_GRAPHS=on
mkdir -p growth/logs field motion/modes
if [[ $# == 0 ]]; then
    for gpu in 0 2; do
        base="growth/logs/worker-$gpu"
        if [[ -s "$base.pid" ]] && kill -0 "$(cat "$base.pid")" 2>/dev/null; then continue; fi
        nohup bash "$0" "$gpu" < /dev/null >>"$base.log" 2>&1 &
        echo "$!" >"$base.pid"
        echo "H200 $gpu pid=$!"
    done
    exit 0
fi
gpu=$1
[[ "$gpu" == 0 || "$gpu" == 2 ]] || exit 2
export CUDA_VISIBLE_DEVICES="$gpu"
exec 8>"growth/logs/gpu-$gpu.lock"
flock -n 8 || exit 0
available() {
    local free
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 72000 )) && (( $(df -Pm . | awk 'END{print $4}') >= 4096 ))
}
stage() {
    local id=$1 name=$2
    echo "$(date -u +%FT%TZ) START GPU=$gpu $id $name"
    python -u -m tools.growth.repeat "$name" "$id" && return 0
    echo "$(date -u +%FT%TZ) RETRY GPU=$gpu $id $name"
    FIBWM_CUDA_GRAPHS=off python -u -m tools.growth.repeat "$name" "$id"
}
echo "$(date -u +%FT%TZ) WAIT GPU=$gpu"
while true; do
    pending=0
    for i in {0..11}; do
        file="growth/logs/job-$i"
        if [[ -e "$file.done" || -e "$file.failed" ]]; then continue; fi
        exec 9>"$file.lock"
        if ! flock -n 9 || [[ -e "$file.done" || -e "$file.failed" ]]; then continue; fi
        pending=1
        if ! available; then exec 9>&-; sleep 40; break; fi
        echo "$(date -u +%FT%TZ) START GPU=$gpu job=$i"
        status=done
        for step in fit direct transfer; do
            if ! stage "$i" "$step" >>"$file.log" 2>&1; then
                status=failed
                echo "Failed stage=$step" >>"$file.log"
                break
            fi
        done
        touch "$file.$status"
        echo "$(date -u +%FT%TZ) $status GPU=$gpu job=$i"
        exec 9>&-
        break
    done
    if (( pending == 0 )); then break; fi
done
echo "$(date -u +%FT%TZ) END GPU=$gpu"
