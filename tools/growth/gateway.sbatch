#!/bin/bash
#SBATCH --partition=V100-32GB,A40,A100
#SBATCH --qos=normal
#SBATCH --job-name=FIBgrowth
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=growth/logs/gpu-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
if [[ "$SLURM_JOB_PARTITION" == V100* ]]; then
    d="/home/infres/$USER/miniconda3/envs/pointnet"
    export LD_LIBRARY_PATH="$d/lib:$LD_LIBRARY_PATH"
fi
export PATH="$d/bin:$PATH" WANDB_MODE=disabled WANDB_DISABLED=true FIBWM_CUDA_GRAPHS=off
export NUMBA_CACHE_DIR="/tmp/ib-growth-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
case "$1" in
    train) exec python -u -m tools.growth.readout ;;
    audit) exec python -u -m tools.growth.audit "$SLURM_ARRAY_TASK_ID" ;;
    *) exit 2 ;;
esac
