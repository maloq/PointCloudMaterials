#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=MotionDev
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --output=motion-dev-%j.log
set -eu
source tools/paired_md/env.sh
export TRANSIT="/scratch/PERSO/$USER/fibwm_20261212_transit" PYTHONWARNINGS=ignore
export NUMBA_CACHE_DIR="/tmp/ib-motion-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR"
"$d/bin/python" -u tools/motion/long_dev.py
tar -C "$TRANSIT" -czf "$TRANSIT/dev320.tgz" dev320
sha256sum "$TRANSIT/dev320.tgz"
