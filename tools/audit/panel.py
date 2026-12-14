"""Independent held-out starts. The original packets stay read-only."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tools.liquid import v3_suite as v3


def panel(group="all"):
    data = v3.read(Path("audit_split.json"))
    normal = [r for r in data if r["split"] == "test" and r["pool"] == "valid"]
    fast = [r for r in data if r["split"] == "test" and r["pool"] == v3.B]
    v3.check_parents(normal + fast)
    if any(r["split"] != "test" for r in normal + fast):
        raise ValueError("Train parent in audit")
    rows = normal + fast
    if group == "normal":
        rows = normal
    if group == "fast":
        rows = fast
    if group == "local":
        rows = [r for r in rows if not str(r["parent"]).startswith("723")]
    if group == "extra":
        rows = [r for r in normal if str(r["parent"]).startswith("723")]
    return sorted(rows, key=lambda r: (r["material"], r["T"], r["parent"]))


def build(r):
    path = v3.packet(r)
    if str(r["parent"]).startswith("723") and not path.with_suffix(".ready").is_file():
        return f"WAIT {path}"
    return v3.expand(r)["parent"]


if __name__ == "__main__":
    import sys

    group, j, n, workers = sys.argv[1:]
    rows = panel(group)[int(j) :: int(n)]
    with ProcessPoolExecutor(int(workers)) as pool:
        for i, k in enumerate(pool.map(build, rows)):
            print(i + 1, len(rows), k, flush=True)
