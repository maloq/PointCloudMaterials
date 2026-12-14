#!/usr/bin/env bash
# Share work across GPUs without restarting a job already in progress.
set -euo pipefail
export WANDB_MODE=disabled WANDB_DISABLED=true FIBWM_CUDA_GRAPHS=on
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lane=$1
mkdir -p motion/logs
train_one() (
    local j="$1" dir="$2" log
    exec 9>"motion/logs/job-$j.lock"
    flock -n 9 || exit 0
    [[ -e "$dir/ready.json" || -e "motion/logs/job-$j.failed" ]] && exit 0
    if [[ -f "motion/logs/active-$j.pid" ]]; then
        pid=$(cat "motion/logs/active-$j.pid")
        while [[ "$(ps -o cmd= -p "$pid" || true)" == "python -u tools/motion/fit.py $j" ]];do
            if [[ "$lane" != "$j" ]];then exit 0;fi
            sleep 8
        done
        [[ -e "$dir/ready.json" ]] && exit 0
    fi
    for attempt in 1 2;do
        log="motion/logs/one-$j-$(date -u +%s).log"
        echo "$(date -u +%T) START $j $attempt $dir $log"
        if python -u tools/motion/fit.py "$j" >"$log" 2>&1 && [[ -f "$dir/ready.json" ]];then
            echo "$(date -u +%T) COMPLETE $j"
            exit 0
        fi
        tail -n 8 "$log"
        sleep 5
    done
    touch "motion/logs/job-$j.failed"
    echo "FAILED $j"
)
jobs=$(python - "$lane" <<'PY'
import sys
from tools.motion.fit import JOBS,folder,MIXED
assert len(JOBS)==(12 if MIXED else 14) and all(k[2]==42 for k in JOBS)
def priority(i):
    if MIXED:
        return (i!=int(sys.argv[1]),i)
    return (i!=int(sys.argv[1]),i<4 and i!=int(sys.argv[1]),i%2,i)
for j in sorted(range(len(JOBS)), key=priority):
    print(j,folder(*JOBS[j]))
PY
)
# Revisit locked jobs if a time-limited worker leaves. Locks are released by the OS.
while true; do
    pending=0
    while read -r j dir; do
        if [[ ! -e "$dir/ready.json" && ! -e "motion/logs/job-$j.failed" ]]; then
            pending=1
            train_one "$j" "$dir"
        fi
    done <<< "$jobs"
    if [[ "$pending" == 0 || "${FIBWM_MIXED:-0}" != 1 ]]; then break; fi
    sleep 45
done
echo END
