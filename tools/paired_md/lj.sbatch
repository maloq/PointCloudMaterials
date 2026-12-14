#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=LJ010
#SBATCH --array=0-3
#SBATCH --cpus-per-task=20
#SBATCH --mem=34G
#SBATCH --time=08:00:00
#SBATCH --output=lj-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
# For the extra 20 temperatures submit with --array=0-1 and argument cold.
case "${1:-base}" in
    base) first=$((SLURM_ARRAY_TASK_ID*440)); count=440 ;;
    cold) first=$((1760+SLURM_ARRAY_TASK_ID*400)); count=400 ;;
    deep) first=2560; count=80; test "$SLURM_ARRAY_TASK_ID" = 0 ;;
    *) exit 2 ;;
esac
seq "$first" "$((first+count-1))" | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/paired_md/lj.py
