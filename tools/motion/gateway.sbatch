#!/bin/bash
#SBATCH --partition=A40,A100
#SBATCH --qos=normal
#SBATCH --job-name=FIBmix
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=10:00:00
#SBATCH --output=motion/logs/gateway-%A_%a.log
set -euo pipefail
source tools/paired_md/env.sh
if [[ "$SLURM_JOB_PARTITION" == V100* ]]; then
    # The CUDA 13 build omits sm_70. Use the cluster's cu118 build for Volta.
    d="/home/infres/$USER/miniconda3/envs/pointnet"
    export LD_LIBRARY_PATH="$d/lib:$LD_LIBRARY_PATH"
fi
export FIBWM_MIXED=1 WANDB_MODE=disabled WANDB_DISABLED=true
export NUMBA_CACHE_DIR="/tmp/ib-motion-$SLURM_JOB_ID-$USER"
mkdir -p "$NUMBA_CACHE_DIR" motion/return
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
j=$SLURM_ARRAY_TASK_ID
case "$j" in
    2|6) src=metals;;
    3|7) src=lj;;
    *) exit 2;;
esac
sha256sum --quiet -c motion/transfer/"$src".sha
if [[ "$src" == lj ]];then sha256sum --quiet -c existing.sha;fi
modes="on off"
if [[ "$SLURM_JOB_PARTITION" == V100* ]]; then modes=off; fi
for graph in $modes;do
    export FIBWM_CUDA_GRAPHS=$graph
    if "$d/bin/python" -u - "$j" <<'PY'
import os
import sys
import json
import torch
from pathlib import Path
from tools.motion.fit import JOBS, fit, folder
j = int(sys.argv[1])
job = JOBS[j]
assert torch.cuda.device_count() == 1
print(torch.__version__, torch.cuda.get_device_name(), job, os.getenv("FIBWM_CUDA_GRAPHS"))
torch.cuda.set_per_process_memory_fraction(0.96)
fit(*job)
path = folder(*job)
info = json.loads((path / "ready.json").read_text())
info.update(cluster="gpu-gw", job=os.environ["SLURM_JOB_ID"], gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__), peak_gib=torch.cuda.max_memory_allocated()/2**30)
(path / "ready.json").write_text(json.dumps(info))
(Path("motion/return") / f"{j}.list").write_text(str(path / "ready.json")+"\n"+str(path / info["attempt"])+"\n")
PY
    then
        tar -czf "motion/return/$j.tgz.part" -T "motion/return/$j.list"
        mv "motion/return/$j.tgz.part" "motion/return/$j.tgz"
        sha256sum "motion/return/$j.tgz" >"motion/return/$j.sha.part"
        mv "motion/return/$j.sha.part" "motion/return/$j.sha"
        echo "EXPORTED $j"
        exit 0
    fi
    echo "FAILED $j with CUDA Graphs $graph"
done
exit 1
