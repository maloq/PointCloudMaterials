#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=retainMD
#SBATCH --cpus-per-task=30
#SBATCH --mem=52G
#SBATCH --time=00:30:00
#SBATCH --output=retain-%j.log
set -euo pipefail
source tools/paired_md/env.sh
seq 0 115 | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/spatial/md_retention.py
"$d/bin/python" -u tools/spatial/md_retention.py combine
tar cf md-reference.tar retention/reference/md.csv.gz retention/reference/probe.npz
sha256sum md-reference.tar
