#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=tttEdges
#SBATCH --cpus-per-task=28
#SBATCH --mem=56G
#SBATCH --time=00:40:00
#SBATCH --output=rate-edges-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
find ../../datasets/thermal_ttt_shape_010ps -mindepth 2 -maxdepth 2 -name '*-*.npz' -print0 | sort -z | xargs -0 -P "$SLURM_CPUS_PER_TASK" -n 8 "$d/bin/python" -u tools/rate/edges.py
"$d/bin/python" tools/rate/edges.py verify
tar cf rate-edges.tar edge_data/raw
sha256sum rate-edges.tar
