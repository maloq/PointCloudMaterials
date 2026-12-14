"""Run a direct test and a transfer for each frozen model. Workers share durable results."""

import os
import subprocess
import sys
import time
from tools.motion.fit import EVAL_JOBS, folder, ROOT
from tools.motion.modes import SOURCES_LIST


def tasklist():
    for direct in (True, False):
        for i, (src, arm, seed) in enumerate(EVAL_JOBS):
            for target in SOURCES_LIST:
                if (src == target) == direct:
                    result = ROOT / "eval" / f"{src}-{arm}-{seed}" / target
                    yield i, target, folder(src, arm, seed) / "ready.json", result / "done.json"


def locked(path):
    import fcntl

    f = path.open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def report():
    lock = locked(ROOT / "logs" / "report.lock")
    if lock is None:
        return
    with lock:
        subprocess.run([sys.executable, "-u", "tools/motion/report.py"], check=True)


def worker():
    deadline = time.monotonic() + 18 * 3600
    logs = ROOT / "logs"
    while time.monotonic() < deadline:
        remaining = 0
        started = False
        for i, target, ready, done in tasklist():
            if done.exists():
                continue
            remaining += 1
            if not ready.exists():
                continue
            key = f"forecast-{i}-{target}"
            lock = locked(logs / (key + ".lock"))
            if lock is None:
                continue
            with lock:
                if done.exists() or (logs / (key + ".failed")).exists():
                    continue
                started = True
                print("START", i, target, time.strftime("%T"), flush=True)
                for attempt in (1, 2):
                    with (logs / f"{key}-{attempt}.log").open("w") as stream:
                        rc = subprocess.run(
                            [sys.executable, "-u", "tools/motion/evaluate.py", str(i), target],
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                        ).returncode
                    if rc == 0 and done.exists():
                        print("READY", i, target, time.strftime("%T"), flush=True)
                        break
                    time.sleep(8)
                else:
                    print("FAILED", i, target, flush=True)
                    (logs / (key + ".failed")).touch()
            break
        if not remaining:
            report()
            print("END", flush=True)
            return
        if not started:
            time.sleep(30)
    raise RuntimeError("Review pending evaluation jobs")


def dashboard():
    deadline = time.monotonic() + 18 * 3600
    while time.monotonic() < deadline:
        report()
        if all(done.exists() for _, _, _, done in tasklist()):
            report()
            print("END", flush=True)
            return
        time.sleep(115)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        assert os.environ["CUDA_VISIBLE_DEVICES"] in ("0", "2")
        worker()
    elif sys.argv[1] == "dashboard":
        dashboard()
    else:
        raise ValueError(sys.argv[1])
