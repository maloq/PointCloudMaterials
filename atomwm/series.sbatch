#!/bin/bash
#SBATCH --job-name=atom-series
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
export ATOM_GRAPH_CAPACITY=64
version="$1"
material="$2"
out="$3"
shift 3
if [[ ! -f "$out/done.json" ]]; then
    python -u -m atomwm.train --version "$version" --material "$material" --seed 777 --out "$out" "$@"
fi
weights="$out/step_960.pt"
python -u -m atomwm.branch_check --weights "$weights" --out "$out/branches.csv"
python -u -m atomwm.evaluate --weights "$weights" --draws 16 --out "eval_$out"
