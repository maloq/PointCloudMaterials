#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=ptmmaps
#SBATCH --cpus-per-task=12
#SBATCH --mem=34G
#SBATCH --time=00:10:00
#SBATCH --output=extra-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
seq 0 159 | xargs -P "$SLURM_CPUS_PER_TASK" -n 10 "$d/bin/python" -u tools/dynamics/extra.py
