#!/bin/bash
#SBATCH --job-name=field_md
#SBATCH --partition=A30,A40,L40S,A100,H100
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:40:00
#SBATCH --output=logs/field-%j.log
set -euo pipefail
run="$PWD"
cd "${1:-../liquid_v42_velocity_777_graph_1215}"
source tools/liquid/v42_env.sh
export PYTHONPATH="$PWD:$run"
python -u -m atomwm.field_audit "$PWD" "$run/r20" "$run/field_on_md"
