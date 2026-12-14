#!/usr/bin/env bash
set -euo pipefail
source tools/liquid/env.sh
gpu=$1
case "$gpu" in 0) slot=0;; 2) slot=1;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
exec 9>"logs/final-$gpu.lock";flock -n 9 || exit 0
# Respect the v1 lock on this GPU until its baseline queue completes.
exec 8>"../liquid_v1/logs/liquid-$gpu.lock";flock 8
while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 56000 ));do sleep 30;done
echo "$(date -u +%FT%TZ) BEGIN E GPU=$gpu"
python -u -m tools.liquid.full "$slot" || FIBWM_CUDA_GRAPHS=off python -u -m tools.liquid.full "$slot"
date -u +%FT%TZ > "logs/E-$gpu.done"
