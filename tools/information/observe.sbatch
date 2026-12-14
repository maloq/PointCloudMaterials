#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=IBmeters
#SBATCH --cpus-per-task=40
#SBATCH --mem=72G
#SBATCH --time=00:40:00
#SBATCH --output=IBobs-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export NUMBA_CACHE_DIR="/tmp/ib-$SLURM_JOB_ID-$USER" PYTHONWARNINGS=ignore
export IB_OUT="/scratch/PERSO/$USER/fibwm_20261212_transit/fate/observed"
mkdir -p "$NUMBA_CACHE_DIR" "$IB_OUT"
seq 0 231 | xargs -P "$SLURM_CPUS_PER_TASK" -n 3 "$d/bin/python" -u tools/information/observe.py
