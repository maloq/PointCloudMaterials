#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=paired_Ni_Al
#SBATCH --cpus-per-task=28
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=md-%j.log
set -euo pipefail
source tools/paired_md/env.sh
seq 0 139 | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/paired_md/panel.py
"$d/bin/python" -u tools/paired_md/panel.py verify
