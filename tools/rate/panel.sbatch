#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=rateMD
#SBATCH --cpus-per-task=32
#SBATCH --mem=72G
#SBATCH --time=00:55:00
#SBATCH --output=rate-md-%j.log
set -euo pipefail
source tools/paired_md/env.sh
n=$("$d/bin/python" tools/rate/panel.py count)
seq 0 $((n-1)) | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 "$d/bin/python" -u tools/rate/panel.py
test "$(find rate_data -name truth.npz | wc -l)" = "$n"
for group in dev blind transfer large
do
  tar cf rate-$group.tar rate_data/$group
  sha256sum rate-$group.tar
done
