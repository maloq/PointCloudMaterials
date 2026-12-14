#!/usr/bin/env bash
# Run only the two base controls on the dedicated single-GPU desktop.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD
export CUDA_VISIBLE_DEVICES=0 FIBWM_MIXED=1 FIBWM_CUDA_GRAPHS=off
export WANDB_MODE=disabled WANDB_DISABLED=true
mkdir -p motion/{logs,return}
exec 9>motion/logs/desktop.lock
flock -n 9 || exit 0
for j in 11 10; do
    if [[ -f motion/return/$j.sha ]];then continue;fi
    if [[ $j == 11 ]];then src=lj;else src=metals;fi
    echo "$(date -Is) waiting for $src"
    deadline=$((SECONDS + 14400))
    while [[ ! -e motion/transfer/$src.ready ]];do
        if (( SECONDS > deadline )); then echo "Missing verified inputs $src";exit 2;fi
        sleep 10
    done
    sha256sum --quiet -c motion/transfer/"$src".sha
    if [[ $j == 11 ]];then grep -v 'motion_truth.npz' existing.sha | sha256sum --quiet -c -;fi
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
    echo "$(date -Is) training $j"
    python -u - "$j" <<'PY'
import json
import sys
import torch
from pathlib import Path
from tools.motion.fit import JOBS, fit, folder
j = int(sys.argv[1])
job = JOBS[j]
assert job[1:] == ("mix_base", 42) and "5090" in torch.cuda.get_device_name()
torch.cuda.set_per_process_memory_fraction(0.90)
fit(*job)
path = folder(*job)
info = json.loads((path / "ready.json").read_text())
info.update(cluster="work-pc", gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30)
(path / "ready.json").write_text(json.dumps(info))
(Path("motion/return") / f"{j}.list").write_text(str(path / "ready.json")+"\n"+str(path / info["attempt"])+"\n")
PY
    tar -czf "motion/return/$j.tgz.part" -T "motion/return/$j.list"
    mv "motion/return/$j.tgz.part" "motion/return/$j.tgz"
    sha256sum "motion/return/$j.tgz" >"motion/return/$j.sha.part"
    mv "motion/return/$j.sha.part" "motion/return/$j.sha"
    echo "$(date -Is) exported $j"
done
