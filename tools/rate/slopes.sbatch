#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=TTTslopes
#SBATCH --array=0-7
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=slopes-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
"$d/bin/python" tools/rate/slopes.py order | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/rate/slopes.py "$SLURM_ARRAY_TASK_ID"
