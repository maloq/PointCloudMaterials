#!/bin/bash
# Receive an audited set of held-out parents in runs/rate_v1, once the new Slurm array finishes.
set -euo pipefail
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled WANDB_DISABLED=true
export PATH=/root/wildfires-h200-env/bin:$PATH
exec 9>rate/slopes.lock
flock -n 9 || exit 0
test ! -e rate/slopes.done || exit 0
test "$#" = 1 && [[ $1 =~ ^[0-9a-f]{64}$ ]] || exit 2
echo "$1  slope-edges.tar" | sha256sum --quiet -c -
python - <<'PY'
from pathlib import Path
import re,tarfile
with tarfile.open("slope-edges.tar") as arch:
    raw=[x for x in arch if x.isfile() and re.fullmatch(r"edge_data/raw/slope_(other|metal)/[0-9]+[.]npz",x.name)]
    assert len({x.name for x in raw})==len(raw)==248
    for x in raw:
        out=Path(x.name)
        assert out.resolve()==Path.cwd()/out
        out.parent.mkdir(parents=True,exist_ok=True)
        data=arch.extractfile(x).read()
        if out.exists():
            assert data==out.read_bytes()
        else:
            tmp=out.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(out)
from tools.rate.edges import SLOPES,verify
verify(SLOPES)
PY
find edge_data/raw/slope_{metal,other} -name '*.npz' -print0 | xargs -0 -P 6 -n 40 python tools/rate/edges.py prefix
python tools/rate/edge_report.py --slopes
# Use only our two project devices. Do not start a new queue alongside an unrelated workload.
available() {
    local gpu="$1" p ids
    ids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    for p in $ids; do
        [[ "$p" =~ ^[0-9]+$ ]] || return 1
        [[ $(readlink "/proc/$p/cwd") == /data/materials_rev_20261209 ]] || return 1
        grep -aqF 'src/ml_exp31_mori_zwanzig_smooth_10seed.py' "/proc/$p/cmdline" || return 1
    done
}
worker() {
    local index="$1" gpu="$2"
    until grep -q '^END ' "rate/edges$index.log" && available "$gpu"; do
        (( SECONDS < 86400 )) || return 1
        sleep 120
    done
    nvidia-smi -i "$gpu" --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    CUDA_VISIBLE_DEVICES="$gpu" python -u tools/rate/edge_queue.py "$index" --slopes
}
worker 0 0 >rate/slopes0.log 2>&1 &
a=$!
worker 1 2 >rate/slopes1.log 2>&1 &
b=$!
wait "$a"
wait "$b"
python tools/rate/edge_report.py --slopes
test "$(find rate/edges/predictions/slope_{metal,other} -type f -name '*.csv'|wc -l)" = 24
date -u >rate/slopes.done
