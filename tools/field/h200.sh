#!/usr/bin/env bash
# Use only the two unrestricted H200s. Preserve earlier jobs and wait for quiet devices.
set -euo pipefail
export PATH="/root/wildfires-h200-env/bin:$PATH"
export WANDB_MODE=disabled WANDB_DISABLED=true FIBWM_CUDA_GRAPHS=on
mkdir -p field/logs
if [[ $# == 0 ]]; then
    for gpu in 0 2; do
        base="field/logs/worker-$gpu"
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
exec 8>"field/logs/gpu-$gpu.lock"
flock -n 8 || exit 0
available() {
    local free
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 110000 ))
}
echo "$(date -u +%FT%TZ) WAIT GPU=$gpu full jobs 0..7"
while true; do
    pending=0
    for j in 0 1 2 3 4 5 6 7; do
        job="field/logs/full-$j"
        if [[ ! -e "$job.done" && ! -e "$job.failed" ]]; then pending=1; break; fi
    done
    if (( pending == 0 )); then break; fi
    # Avoid the brief memory gap at a process handover on the previous queue.
    if ! available; then sleep 60; continue; fi
    sleep 60
    if ! available; then continue; fi
    for j in 0 1 2 3 4 5 6 7; do
        job="field/logs/full-$j"
        exec 9>"$job.lock"
        if ! flock -n 9 || [[ -e "$job.done" || -e "$job.failed" ]]; then continue; fi
        echo "$(date -u +%FT%TZ) START GPU=$gpu job=$j"
        if bash tools/field/job.sh full "$j" >>"$job.log" 2>&1; then
            touch "$job.done"
            echo "$(date -u +%FT%TZ) DONE $j"
        else
            touch "$job.failed"
            echo "$(date -u +%FT%TZ) FAILED $j"
        fi
        exec 9>&-
        break
    done
done
echo "$(date -u +%FT%TZ) END GPU=$gpu"
