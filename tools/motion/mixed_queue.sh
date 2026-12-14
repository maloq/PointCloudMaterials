#!/usr/bin/env bash
# Run in a separate directory. Set GPU1_UNTIL to an authorized Unix deadline or omit GPU 1.
set -euo pipefail
export FIBWM_MIXED=1 WANDB_MODE=disabled WANDB_DISABLED=true PYTHONPATH=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p motion/logs
old=../motion_v2/motion/logs
alive() {
    local f="$old/$1.pid" pid
    [[ -s "$f" ]] || return 1
    pid=$(cat "$f")
    [[ "$(readlink "/proc/$pid/cwd" || true)" == "$(realpath ../motion_v2)" ]]
}
if [[ "$#" == 0 ]]; then
    start() {
        local name="$1" gpu="$2" log="motion/logs/$1" remaining
        if [[ -s "$log.pid" ]] && kill -0 "$(cat "$log.pid")" 2>/dev/null; then return; fi
        local -a limit=()
        if [[ "$gpu" == 1 ]]; then
            remaining=$(( ${GPU1_UNTIL:-0} - $(date +%s) - 10 ))
            if (( remaining <= 3 )); then return; fi
            limit=(timeout -k 3s "$remaining")
        fi
        CUDA_VISIBLE_DEVICES="$gpu" nohup "${limit[@]}" bash "$0" "$@" >>"$log.log" 2>&1 </dev/null &
        echo "$!" >"$log.pid"
        echo "$name" "$!" "$gpu"
    }
    start dashboard 0
    start check0 0
    start check2 2
    start first1 1 1
    start first0 0 0
    start first2 2 2
    start second0 0 3
    start second2 2 4
    start second1 1 5
    exit 0
fi
name=$1
gpu=$2
case "$name" in
    dashboard) exec python -u tools/motion/post.py dashboard ;;
    check*)
        # Do not overlap two heavy evaluation processes on a training device.
        while alive "post$gpu"; do sleep 60; done
        exec python -u tools/motion/post.py worker ;;
esac
case "$gpu" in
    0) lanes="0 2";;
    2) lanes="1 3";;
    1) lanes="4 5";;
    *) exit 2;;
esac
# GPU 1 has no postprocessing. GPU 0 and 2 already share memory with other work.
max_old=1
if [[ "$name" == second* ]]; then max_old=0; fi
if [[ "$name" == first1 ]]; then max_old=2; fi
while : ; do
    active=0
    for lane in $lanes; do
        if alive "twelve-lane-$lane"; then active=$((active+1)); fi
    done
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( active <= max_old && free >= 55500 )); then break; fi
    sleep 45
done
echo "START $(date -u +%T) GPU $gpu free $free MiB"
exec bash tools/motion/lane.sh "$3"
