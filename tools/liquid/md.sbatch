#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=liquid_MD
#SBATCH --array=0-10%3
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --output=logs/md-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
export WANDB_MODE=disabled WANDB_DISABLED=true
i=$SLURM_ARRAY_TASK_ID
end=$((80+16*i+15))
if ((end>251)); then end=251; fi
seq "$((80+16*i))" "$end" | xargs -P 8 -n 1 "$d/bin/python" -u -m tools.liquid.melts
