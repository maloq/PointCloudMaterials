#!/bin/bash
set -euo pipefail
export pcm=$HOME/code/PointCloudMaterials d=$HOME/.local/share/miniforge3/envs/pointnet-torch214
export PATH=$pcm/.venv/bin:$PATH LD_LIBRARY_PATH=$pcm/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$d/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD:$d/lib/python3.12/site-packages
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OVITO_THREAD_COUNT=1 WANDB_MODE=disabled
ulimit -c 0
exec 9>logs/queue.lock
flock -n 9 || exit 1
mkdir -p liquid/packets liquid/large
# Harvest completed trajectories concurrently with the next simulation.
python -u -m tools.liquid.harvest >logs/harvest.log 2>&1 &
reader=$!
args=(128 144 -1 -2)
for ((i=80;i<252;i++)); do
    args+=("$i")
    if (( (i-80)%30==29 )); then args+=("$((-3-(i-80)/30))"); fi
done
for ((i=8;i<=48;i++));do args+=("-$i");done
python -u -m tools.liquid.work_gpu "${args[@]}"
wait "$reader"
echo COMPLETE
