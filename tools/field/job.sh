#!/usr/bin/env bash
# One paired short fit or one full fit. Stages are resumable after preemption.
set -eu -o pipefail
export WANDB_MODE=disabled WANDB_DISABLED=true PYTHONPATH=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
schedule=$1
case "$schedule" in
    short) ids=("$((2*$2))" "$((2*$2+1))");;
    full) ids=("$2");;
    *) exit 2;;
esac
mkdir -p field/logs
run_step() {
    local script="$1"
    shift
    echo "$(date -u +%FT%TZ) $script $*"
    if python -u "tools/field/$script.py" "$@"; then return 0; fi
    echo "retry $script $* (eager)"
    FIBWM_CUDA_GRAPHS=off python -u "tools/field/$script.py" "$@"
}
for id in "${ids[@]}"; do
    run_step fit "$schedule" "$id"
done
for mode in direct transfer; do
    for id in "${ids[@]}"; do
        run_step evaluate "$schedule" "$id" "$mode"
    done
done
if [[ "$schedule" == short ]]; then
    # A unique output per pair, also safe on NFS without cross-node locking.
    python -u tools/field/report.py "$2"
fi
echo "$(date -u +%FT%TZ) FINISHED $schedule $2"
