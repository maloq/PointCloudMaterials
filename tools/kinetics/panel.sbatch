#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=fullHolds
#SBATCH --cpus-per-task=32
#SBATCH --mem=56G
#SBATCH --time=00:40:00
#SBATCH --output=continuous-%j.log
set -euo pipefail
source tools/paired_md/env.sh
seq 0 115 | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/kinetics/panel.py
test "$(find continuous -name complete | wc -l)" = 116
tar cf stats.tar continuous/train/*/*/stats.npz
tar cf prefix.tar prefix
tar cf dev.tar continuous/dev
tar cf blind.tar continuous/blind
sha256sum stats.tar prefix.tar dev.tar blind.tar > continuous.sha256
