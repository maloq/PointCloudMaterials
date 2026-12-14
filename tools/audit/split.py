"""Two-way manifest for liquid_v3, without moving or relabeling historical runs."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

SEED = 121470
DEST = Path("audit_split.json")


def rank(x):
    return hashlib.sha256(f"{SEED}/{x}".encode()).hexdigest()


def split(rows, keep_train=True):
    """Preserve existing fit parents. Balance each material, cycle temperatures."""
    for k in ("parent", "initial"):
        if any(not r[k] for r in rows) or len({r[k] for r in rows}) != len(rows):
            raise ValueError(f"Duplicated or missing {k}")
    train = {r["parent"] for r in rows if keep_train and r["split"] == "train"}
    counts = Counter(r["material"] for r in rows)
    goals = {m: 7 * n // 10 for m, n in counts.items()}
    for m in sorted(counts, key=lambda x: (-(7 * counts[x] % 10), x))[
        : (7 * len(rows) + 5) // 10 - sum(goals.values())
    ]:
        goals[m] += 1
    for m, n in goals.items():
        by_t = defaultdict(list)
        for r in rows:
            if r["material"] == m and r["parent"] not in train:
                by_t[r.get("cooling_ps", 20), r["T"]].append(r["parent"])
        add = n - counts[m] + sum(map(len, by_t.values()))
        if add < 0:
            raise ValueError("Too many existing training parents for 70%")
        keys = sorted(by_t, key=lambda k: (k[0], rank((k, m))))
        candidates = [
            p
            for layer in zip_longest(*(sorted(by_t[k], key=rank) for k in keys))
            for p in layer
            if p is not None
        ]
        train.update(candidates[:add])
    result = [
        dict(r, source_split=r["split"], split="train" if r["parent"] in train else "test")
        for r in rows
    ]
    if len(train) != (7 * len(rows) + 5) // 10:
        raise ValueError("Incorrect fraction")
    return result


def publish(path, rows):
    payload = json.dumps(rows, sort_keys=True, indent=2)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Changed inputs for frozen split")
    path.write_text(payload)
    print(
        path,
        Counter((r["material"], r["split"]) for r in rows),
        hashlib.sha256(payload.encode()).hexdigest(),
    )


if __name__ == "__main__":
    small = [
        r
        for f in ("v3_data", "v3_quench_data")
        for r in json.loads(Path(f"liquid/{f}.json").read_text())
    ]
    if len(small) != 1134:
        raise ValueError("Incomplete manifest")
    publish(DEST, split(small))
    large = [
        dict(r, initial=r["initial_sha256"])
        for p in Path("liquid_v3/packets").glob("*.json")
        if (r := json.loads(p.read_text()))["n"] == 8192
    ]
    if len(large) == 180:
        publish(
            Path("audit_split8192.json"), split(sorted(large, key=lambda r: r["parent"]), False)
        )
