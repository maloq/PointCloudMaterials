#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=MDmeters
#SBATCH --cpus-per-task=24
#SBATCH --mem=34G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=real-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
export MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
seq "$SLURM_ARRAY_TASK_ID" 2 159 | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 "$d/bin/python" -u tools/fate/meter_md.py
