#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=IBmemory
#SBATCH --cpus-per-task=20
#SBATCH --mem=26G
#SBATCH --time=00:40:00
#SBATCH --output=memory-%j.log
set -euo pipefail
source tools/paired_md/env.sh
seq 0 140 | xargs -P "$SLURM_CPUS_PER_TASK" -n 4 "$d/bin/python" -u tools/dynamics/panel.py
