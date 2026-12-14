#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=IBmeter
#SBATCH --cpus-per-task=18
#SBATCH --mem=34G
#SBATCH --time=00:28:00
#SBATCH --output=IBmeter-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export NUMBA_CACHE_DIR="/tmp/ib-$SLURM_JOB_ID-$USER" PYTHONWARNINGS=ignore
export IB_OUT="/scratch/PERSO/$USER/fibwm_20261212_transit/fate/lj_audit"
mkdir -p "$NUMBA_CACHE_DIR" "$IB_OUT"
seq 0 17 | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/information/lj_meter.py
