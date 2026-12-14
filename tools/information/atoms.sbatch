#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=IBaudit
#SBATCH --cpus-per-task=32
#SBATCH --mem=56G
#SBATCH --time=00:40:00
#SBATCH --output=IBaudit-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export NUMBA_CACHE_DIR="/tmp/ib-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR" fate/audit
seq 0 263 | xargs -P "$SLURM_CPUS_PER_TASK" -n 4 "$d/bin/python" -u tools/information/atoms.py
