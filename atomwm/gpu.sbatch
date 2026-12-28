#!/bin/bash
#SBATCH --job-name=atom
#SBATCH --partition=A30,A40,L40S,A100,H100
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=18:00:00
#SBATCH --output=logs/atom-%j.log
set -euo pipefail
source tools/liquid/v42_env.sh
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/atom-${SLURM_JOB_ID}-triton"
python -u -m "$@"
