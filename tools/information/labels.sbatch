#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=IBphase
#SBATCH --cpus-per-task=8
#SBATCH --mem=10G
#SBATCH --time=00:26:00
#SBATCH --output=IBphase-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export NUMBA_CACHE_DIR="/tmp/ib-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR" fate/phase0
seq 0 7 | xargs -P 8 -I {} "$d/bin/python" -u tools/information/labels.py {} 8
