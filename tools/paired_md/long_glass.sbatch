#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=LJ300
#SBATCH --cpus-per-task=28
#SBATCH --mem=68G
#SBATCH --time=06:00:00
#SBATCH --output=ljlong-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
g=tools/paired_md/long_glass.py
"$d/bin/python" "$g" list | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u "$g"
"$d/bin/python" "$g" report
