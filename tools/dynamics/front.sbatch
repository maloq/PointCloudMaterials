#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=front
#SBATCH --cpus-per-task=16
#SBATCH --mem=34G
#SBATCH --time=00:10:00
#SBATCH --output=front-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
seq 0 159 | xargs -P "$SLURM_CPUS_PER_TASK" -n 5 "$d/bin/python" -u tools/dynamics/front.py
