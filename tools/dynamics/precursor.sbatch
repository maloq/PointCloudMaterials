#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=preorder
#SBATCH --cpus-per-task=24
#SBATCH --mem=34G
#SBATCH --time=00:40:00
#SBATCH --output=precursor-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
seq 0 159 | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 "$d/bin/python" -u tools/dynamics/precursor.py
