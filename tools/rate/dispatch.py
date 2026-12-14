"""Resumable per-GPU queues with independent completion checks."""

import argparse
import os
import subprocess
import sys
import time
import fcntl
from tools.rate.train import FITS, ROOT, matrix, folder, CONFIRM


def run(stage, index, limit):
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        WANDB_MODE="disabled",
        WANDB_DISABLED="true",
        FIBWM_CUDA_GRAPHS="on",
        OMP_NUM_THREADS="1",
    )
    todo = list(matrix())
    assert len(set(todo)) == len(todo)
    external = stage in ("transfer", "large")
    if external:
        todo = [(tag, s) for s in FITS[:3] for tag in CONFIRM]
    if limit:
        todo = todo[:limit]
    for j, (tag, seed) in enumerate(todo):
        # All new slow fits of a given seed have a single producer.
        owner = j % 2 if seed in FITS[:3] else FITS.index(seed) % 2
        if not external and owner != index:
            continue
        task = f"{stage}-{tag}-{seed}"
        root = folder(tag, seed)
        result = root / (
            f"{stage}.json" if external else "ready.json" if stage == "train" else "done.json"
        )
        if result.exists():
            continue
        with (logs / (task + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if result.exists():
                continue
            if stage != "train":
                start = time.monotonic()
                while not (root / "ready.json").exists():
                    if (
                        logs / f"train-{tag}-{seed}.failed"
                    ).exists() or time.monotonic() - start > 7200:
                        break
                    time.sleep(10)
                if not (root / "ready.json").exists():
                    print("MISSING", task, flush=True)
                    continue
            print("START", task, time.strftime("%F %T"), flush=True)
            stamp = logs / (task + ".failed")
            for retry in range(2):
                out = logs / f"{task}.log"
                with out.open("a") as sink:
                    script = "evaluate" if external else stage
                    argv = [sys.executable, "-u", f"tools/rate/{script}.py", tag, str(seed)]
                    if external:
                        argv.append(stage)
                    status = subprocess.run(argv, env=env, stdout=sink, stderr=subprocess.STDOUT)
                if status.returncode == 0 and result.is_file():
                    stamp.unlink(missing_ok=True)
                    print("DONE", task, time.strftime("%F %T"), flush=True)
                    break
                print("RETRY", task, status.returncode, flush=True)
                time.sleep(3)
            else:
                stamp.write_text(f"exit {status.returncode} at {time.time()}")
                print("FAILED", task, flush=True)
    print("END", stage, index, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "evaluate", "transfer", "large"])
    p.add_argument("index", type=int, choices=(0, 1))
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    run(args.stage, args.index, args.limit)
