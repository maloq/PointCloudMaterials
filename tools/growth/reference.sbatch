#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=FIBgroups
#SBATCH --time=01:20:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=26G
#SBATCH --output=growth/logs/groups-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
export WANDB_MODE=disabled WANDB_DISABLED=true NUMBA_CACHE_DIR="/tmp/ib-growth-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR"
groups=(train Ni Al)
exec "$d/bin/python" -u -m tools.growth.reference "${groups[$SLURM_ARRAY_TASK_ID]}"
