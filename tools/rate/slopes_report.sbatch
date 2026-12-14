#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --job-name=TTTcurves
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=slope-report-%j.log
set -euo pipefail
source tools/paired_md/env.sh
"$d/bin/python" tools/rate/edge_report.py --md-slopes
tar cf slope-edges.tar edge_data/raw/slope_metal edge_data/raw/slope_other rate/edges/report/slopes_only
sha256sum slope-edges.tar > slope-edges.tar.sha256
cat slope-edges.tar.sha256
