#!/bin/bash
#SBATCH --partition=V100-32GB,A40,A100
#SBATCH --qos=normal
#SBATCH --job-name=FIBfield
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=field/logs/slurm-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
if [[ "$SLURM_JOB_PARTITION" == V100* ]]; then
    d="/home/infres/$USER/miniconda3/envs/pointnet"
    export LD_LIBRARY_PATH="$d/lib:$LD_LIBRARY_PATH"
fi
export PATH="$d/bin:$PATH" WANDB_MODE=disabled WANDB_DISABLED=true
export NUMBA_CACHE_DIR="/tmp/ib-field-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
export FIBWM_CUDA_GRAPHS=off
if [[ "${1:-}" == stress ]]; then
    exec python -u tools/field/stress.py
fi
# Keep both sources on one device per seed. Alternate which source runs first.
i=$SLURM_ARRAY_TASK_ID
status=0
for pair in "$((2*i+(i%2)))" "$((2*i+1-(i%2)))"; do
    bash tools/field/job.sh short "$pair" || status=1
done
exit "$status"
