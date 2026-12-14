#!/usr/bin/env bash
set -euo pipefail
mkdir -p field/logs
array=$(sbatch --parsable --array=0-9%4 tools/field/gateway.sbatch)
echo "$array" | tee field/logs/array.id
sbatch --parsable --partition=CPU --qos=normal --dependency="afterany:${array%%;*}" \
    --job-name=FIBpaired --time=00:10:00 --cpus-per-task=1 --mem=6G \
    --output=field/logs/paired-%j.log \
    --wrap='set -e; . tools/paired_md/env.sh; export WANDB_MODE=disabled WANDB_DISABLED=true; "$d/bin/python" -u tools/field/report.py' \
    | tee field/logs/report.id
