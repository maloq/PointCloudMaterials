"""Resume the extra-temperature checks without changing the existing experiment matrix."""

import fcntl
import os
import subprocess
import sys
import time
from tools.rate.edge_run import EDGE, jobs
from tools.rate.train import ROOT, folder


def run(index):
    logs = EDGE / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WANDB_MODE="disabled", WANDB_DISABLED="true", OMP_NUM_THREADS="1")
    for tag, seed, band in jobs(index, slopes="--slopes" in sys.argv):
        task = f"{band}-{tag}-{seed}"
        out = EDGE / "predictions" / band / f"{tag}-{seed}.csv"
        with (logs / f"{task}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if out.exists():
                continue
            begin = time.monotonic()
            while not (folder(tag, seed) / "ready.json").is_file():
                if (
                    ROOT / "logs" / f"train-{tag}-{seed}.failed"
                ).exists() or time.monotonic() - begin > 10800:
                    break
                time.sleep(15)
            if not (folder(tag, seed) / "ready.json").is_file():
                print("MISSING", task, flush=True)
                continue
            flag = logs / f"{task}.failed"
            print("START", task, time.strftime("%F %T"), flush=True)
            for attempt in range(2):
                with (logs / f"{task}.log").open("a") as stream:
                    status = subprocess.run(
                        [sys.executable, "-u", "tools/rate/edge_run.py", tag, str(seed), band],
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                if status.returncode == 0 and out.is_file():
                    flag.unlink(missing_ok=True)
                    print("DONE", task, time.strftime("%F %T"), flush=True)
                    break
                time.sleep(5)
            else:
                flag.write_text(str(status.returncode))
                print("FAILED", task, flush=True)
    print("END", index, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
