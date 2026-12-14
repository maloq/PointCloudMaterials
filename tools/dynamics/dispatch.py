"""Resume separate readers of completed, immutable model pairs."""

import sys
import subprocess
import time
from tools.dynamics.fit import ROOT, VARIANTS, SEEDS, files


def queue(which, index, total):
    order = ("base", "rolling", "all", "both", "memory", "clock", "roll_memory", "roll_clock")
    if which == "limited":
        order = tuple(t for t in VARIANTS if t.startswith("hard"))
        which = "long"
    elif which != "long":
        order += tuple(t for t in VARIANTS if t.startswith("hard"))
    tasks = [(t, s) for t in order for s in SEEDS]
    for tag, seed in tasks[index::total]:
        stage = ROOT / which
        if (stage / f"{tag}-{seed}.csv.gz").exists():
            continue
        _, weights = files(tag, seed)
        for _ in range(240):
            if weights.is_file() and (
                tag in ("base", "hard") or weights.with_name("ready.json").is_file()
            ):
                break
            time.sleep(5)
        else:
            raise TimeoutError(str(weights))
        print("START", tag, seed, time.strftime("%T"), flush=True)
        subprocess.run(
            [sys.executable, "-u", "tools/dynamics/evaluate.py", tag, str(seed), which], check=True
        )
    print("END", flush=True)


if __name__ == "__main__":
    queue(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
