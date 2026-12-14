#!/bin/bash
set -euo pipefail
source tools/paired_md/env.sh
export WANDB_MODE=disabled WANDB_DISABLED=true MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="/tmp/ib-audit-$USER-${SLURM_JOB_ID:-0}"
mkdir -p "$NUMBA_CACHE_DIR" results
if [[ "$1" == panel ]]; then set -- panel "$2" "${SLURM_ARRAY_TASK_ID:-0}" "$4" "$5"; fi
exec "$d/bin/python" -u -m "tools.audit.$1" "${@:2}"
