#!/bin/bash
set -euo pipefail
export pcm=$HOME/code/PointCloudMaterials d=$HOME/.local/share/miniforge3/envs/pointnet-torch214
export PATH=$pcm/.venv/bin:$PATH LD_LIBRARY_PATH=$pcm/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$d/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD:$d/lib/python3.12/site-packages
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OVITO_THREAD_COUNT=1 WANDB_MODE=disabled
ulimit -c 0
exec flock -n logs/dense.lock python -u -m tools.liquid.dense
