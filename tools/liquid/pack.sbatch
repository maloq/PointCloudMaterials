#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=liquid_PTM
#SBATCH --cpus-per-task=16
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pack-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
export WANDB_MODE=disabled WANDB_DISABLED=true NUMBA_CACHE_DIR="/tmp/ib-liquid-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR"
a=$((FROM+SLURM_ARRAY_TASK_ID*40))
b=$((a+40))
if (( b>UNTIL ));then b=$UNTIL;fi
for ((i=a; i<b; i+=2)); do
    j=$((i+2)); if ((j>b)); then j=$b; fi
    echo "$i $j"
done | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 "$d/bin/python" -u -m tools.liquid.pack
