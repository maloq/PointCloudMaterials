#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=sourceMD
#SBATCH --cpus-per-task=20
#SBATCH --mem=22G
#SBATCH --time=00:20:00
#SBATCH --output=audit-%j.log
set -euo pipefail
source tools/paired_md/env.sh
seq 0 57 | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/kinetics/truth.py
test "$(find audit/train -name truth.npz | wc -l)" = 58
tar cf truth.tar audit/train
sha256sum truth.tar
