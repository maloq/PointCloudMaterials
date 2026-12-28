#!/bin/bash
#SBATCH --job-name=atom_data
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=9G
#SBATCH --output=logs/pack-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/infres/vmorozov/miniconda3/envs/pointnet-torch214/bin/python -u -m atomwm.data "$@"
