#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=sphereRef
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=tail-%j.log
set -euo pipefail
source tools/paired_md/env.sh
mkdir -p reference
seq 0 23 | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/pilot/tail_md.py
test "$(find reference -name '*.npz' | wc -l)" = 24
tar czf reference.tgz reference
