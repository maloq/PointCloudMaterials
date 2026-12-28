#!/usr/bin/env bash
# The Slurm allocation sets CUDA_VISIBLE_DEVICES. Use the same torch as the local GW runs.
set -euo pipefail
export PYTHONPATH="$PWD"
venv=/home/infres/vmorozov/miniconda3/envs/pointnet-torch214
export PATH="$venv/bin:$PATH"
export LD_LIBRARY_PATH="$venv/lib/python3.12/site-packages/nvidia/cu13/lib:$venv/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled WANDB_DISABLED=true PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/v42-$SLURM_JOB_ID-numba"
export PYTORCH_ALLOC_CONF=expandable_segments:True
ulimit -c 0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
