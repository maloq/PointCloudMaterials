#!/usr/bin/env bash
set -euo pipefail
source tools/liquid/env.sh
export CUDA_VISIBLE_DEVICES=0
exec 7>logs/observe.lock
flock -n 7 || exit 0
while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 28000 ));do sleep 30;done
python -u -m tools.liquid.observe
date -u +%FT%TZ >logs/observe.done
