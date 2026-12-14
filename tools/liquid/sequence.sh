#!/usr/bin/env bash
set -euo pipefail
source tools/liquid/env.sh
gpu=$1
case "$gpu" in 0) slot=0;; 2) slot=1;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
exec 7>"logs/sequence-$gpu.lock"; flock -n 7 || exit 0
exec 8>"logs/liquid-$gpu.lock"; flock 8
run_phase() {
    local name=$1
    shift
    if [[ -s "logs/$name-$gpu.done" ]]; then return; fi
    while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 56000 )); do sleep 30; done
    echo "$(date -u +%FT%TZ) BEGIN $name GPU=$gpu"
    python -u -m "$@" >"logs/$name-$gpu.log" 2>&1 || {
        echo "retry $name"
        FIBWM_CUDA_GRAPHS=off python -u -m "$@" >>"logs/$name-$gpu.log" 2>&1 || { echo "FAILED $name"; exit 1; }
    }
    date -u +%FT%TZ > "logs/$name-$gpu.done"
}
run_phase B tools.liquid.series B "$slot"
run_phase CD tools.liquid.series CD "$slot"
echo "DONE GPU $gpu"
