#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=LJfields
#SBATCH --cpus-per-task=28
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --output=ljfields-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
seq 0 2639 | xargs -P "$SLURM_CPUS_PER_TASK" -n 6 "$d/bin/python" -u tools/paired_md/lj_data.py
"$d/bin/python" -u tools/paired_md/lj_data.py report
