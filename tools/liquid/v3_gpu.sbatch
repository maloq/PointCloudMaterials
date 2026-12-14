#!/bin/bash
#SBATCH --partition=A40
#SBATCH --qos=normal
#SBATCH --job-name=liquid_v3_MD
#SBATCH --array=0-19
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=/home/ids/vmorozov/ml_world_models_20261207/runs/liquid_v3_md/logs/v3-%A_%a.log
set -euo pipefail
cd /home/ids/vmorozov/ml_world_models_20261207/runs/liquid_v3_md
export pcm=/home/ids/vmorozov/rmwm_cluster
export d=/home/infres/vmorozov/miniconda3/envs/pointnet-torch214
cu="$d/lib/python3.12/site-packages/nvidia/cu13"
export LD_LIBRARY_PATH="/home/ids/vmorozov/rmwm_h3_ptm_noble_phR3hZZt/usr/lib/x86_64-linux-gnu:$cu/lib:$d/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OVITO_THREAD_COUNT=1 WANDB_MODE=disabled
export NUMBA_CACHE_DIR="/tmp/ib-v3-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}-$USER"
mkdir -p "$NUMBA_CACHE_DIR" logs liquid_v3/packets
ulimit -c 0
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
"$d/bin/python" -u -m tools.liquid.campaign_v3 shard "$SLURM_ARRAY_TASK_ID" 20 "${FAST_COOL_PS:-2}"
