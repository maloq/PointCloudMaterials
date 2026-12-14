"""Keep a local queue slot reserved while Slurm trains it. Publish only verified pairs."""

import fcntl
import json
from pathlib import Path
import sys
import time
import tarfile
import tempfile

from tools.motion.fit import JOBS, MIXED, ROOT, folder, restore_run


def receive(j):
    if not MIXED or j not in {2, 3, 6, 7, 10, 11}:
        raise ValueError("Unexpected gateway task")
    expected = "work-pc" if j in (10, 11) else "gpu-gw"
    job = JOBS[j]
    dest = folder(*job)
    with (ROOT / "logs" / f"job-{j}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            raise FileExistsError(dest)
        inbox = ROOT / "return"
        inbox.mkdir(exist_ok=True)
        end = time.monotonic() + 14 * 3600
        archive = inbox / f"{j}.tgz"
        print("RESERVED", j, dest, flush=True)
        while not archive.is_file():
            if (inbox / f"{j}.release").exists() or time.monotonic() > end:
                print("Released to local queue", j, flush=True)
                return
            time.sleep(20)
        with tempfile.TemporaryDirectory(dir=inbox) as tmp:
            with tarfile.open(archive, "r:gz") as t:
                for m in t:
                    if (
                        not (m.isfile() or m.isdir() or m.islnk())
                        or not Path(m.name).is_relative_to(dest)
                        or ".." in Path(m.name).parts
                    ):
                        raise ValueError(m.name)
                t.extractall(tmp, filter="data")
            src = Path(tmp) / dest
            info = json.loads((src / "ready.json").read_text())
            if (info["source"], info["arm"], info["seed"]) != job or info["cluster"] != expected:
                raise ValueError("Wrong remote job")
            if not 1 <= info["best_epoch"] <= 12 or Path(info["attempt"]).name != info["attempt"]:
                raise ValueError("Invalid run metadata")
            for epoch in {12, info["best_epoch"]}:
                restore_run(src / info["attempt"], *job, device="cpu", epoch=epoch)
            dest.parent.mkdir(exist_ok=True)
            src.rename(dest)
        print("IMPORTED", j, dest, flush=True)


if __name__ == "__main__":
    receive(int(sys.argv[1]))
