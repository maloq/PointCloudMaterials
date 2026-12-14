#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=MotionTruth
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --output=motion-truth-%j.log
set -eu
source tools/paired_md/env.sh
export TRANSIT="/scratch/PERSO/$USER/fibwm_20261212_transit" PYTHONWARNINGS=ignore
export NUMBA_CACHE_DIR="/tmp/ib-motion-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR"
"$d/bin/python" -u tools/motion/targets.py
sha256sum "$TRANSIT/motion_truth.npz"
