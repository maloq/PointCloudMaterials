#!/usr/bin/env bash
set -euo pipefail
source tools/liquid/env.sh
gpu=${1:-}
case "$gpu" in 0) slot=0;; 2) slot=1;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
mkdir -p logs
exec 9>"logs/v3-$gpu.lock"
flock -n 9 || exit 0
exec 8>>"../liquid_v2/logs/final-$gpu.lock"
flock 8
while true; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free >= 56000 )); then break; fi
    sleep 30
done
echo "$(date -u +%FT%TZ) BEGIN v3 GPU=$gpu"
(
    flock 7
    while [[ ! -f liquid_v3/packets/COMPLETE ]]; do
        sleep 30
    done
    python -u -m tools.liquid.v3_suite prepare
) 7>logs/v3-prepare.lock
python -u -m tools.liquid.v3_suite run "$slot" ||
    FIBWM_CUDA_GRAPHS=off python -u -m tools.liquid.v3_suite run "$slot"
date -u +%FT%TZ > "logs/v3-$gpu.done"
