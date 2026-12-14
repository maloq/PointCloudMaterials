#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=MDstarts
#SBATCH --cpus-per-task=16
#SBATCH --mem=18G
#SBATCH --time=00:45:00
#SBATCH --output=starts-%j.log
set -euo pipefail
source tools/paired_md/env.sh
seq 0 159 | xargs -P "$SLURM_CPUS_PER_TASK" -n 5 "$d/bin/python" -u tools/fate/origins.py
