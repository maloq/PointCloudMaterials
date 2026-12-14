#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=LJglass
#SBATCH --cpus-per-task=26
#SBATCH --mem=34G
#SBATCH --time=00:40:00
#SBATCH --output=ljglass-%j.log
set -euo pipefail
source tools/paired_md/env.sh
export PYTHONWARNINGS=ignore
g=tools/paired_md/glass.py
"$d/bin/python" "$g" list | xargs -P "$SLURM_CPUS_PER_TASK" -n 6 "$d/bin/python" -u "$g"
"$d/bin/python" "$g" summary
