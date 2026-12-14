#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=whereMD
#SBATCH --cpus-per-task=30
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=where-%j.log
set -euo pipefail
source tools/paired_md/env.sh
root=spatial
flag=()
tag=""
if [[ "${1:-}" == "--growing" ]]
then
    root=spatial/growing
    flag=(--growing)
    tag=grow-
fi
mkdir -p "$root"/{md,histories}
seq 0 57 | xargs -P "$SLURM_CPUS_PER_TASK" -I {} "$d/bin/python" -u tools/spatial/targets.py {} "${flag[@]}"
test "$(find "$root/md" -name '*.npz' | wc -l)" = 58
tar cf "${tag}events.tar" "$root/md"
tar cf "${tag}histories.tar" "$root/histories"
sha256sum "${tag}events.tar" "${tag}histories.tar"
