#!/usr/bin/env bash
set -euo pipefail
source tools/liquid/env.sh
gpu=$1
case "$gpu" in
    0) tasks=(base-777 cap-137 white-777);;
    2) tasks=(cap-777 base-137 white-137);;
    *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES="$gpu"
exec 8>"logs/liquid-$gpu.lock"
flock -n 8 || exit 1
for task in "${tasks[@]}"; do
    if [[ -s "liquid/pilots/$task/ready.json" ]]; then continue; fi
    while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 56000 )); do sleep 30; done
    echo "$(date -u +%FT%TZ) BEGIN $task"
    python -u -m tools.liquid.pilot "${task%-*}" "${task#*-}" > "logs/$task.log" 2>&1 || {
        FIBWM_CUDA_GRAPHS=off python -u -m tools.liquid.pilot "${task%-*}" "${task#*-}" >>"logs/$task.log" 2>&1 || { echo "FAILED $task"; exit 1; }
    }
done
echo "DONE GPU $gpu"
