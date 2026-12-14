#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=PTMfate
#SBATCH --cpus-per-task=24
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=fate-%A_%a.log
#SBATCH --array=0-3
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
id=$SLURM_ARRAY_TASK_ID
if ((id < 2)); then
  group=metals
  count=160
else
  group=LJ
  count=192
fi
seq "$((id%2))" 2 "$((count-1))" | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 "$d/bin/python" -u tools/fate/atoms.py "$group"
