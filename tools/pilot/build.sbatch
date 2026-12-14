#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=sphereData
#SBATCH --cpus-per-task=20
#SBATCH --mem=34G
#SBATCH --time=00:40:00
#SBATCH --output=build-%j.log
set -euo pipefail
source tools/paired_md/env.sh
"$d/bin/python" -u tools/pilot/build.py
