"""Count independent liquid starts and subsequent events on training data only."""
import csv
import json
from pathlib import Path
import numpy as np

P = Path("liquid")


def count():
    used = set()
    seen = set()
    for r in json.loads((P / "cases.json").read_text()):
        if r["split"] != "train":
            continue
        i = r["parent"]
        with np.load(P / "packets" / f"{i}.npz") as a:
            assert a["split"] == "train" and a["seed"] == i
            assert a["step_ps"] == .1 and a["history_fields"] == 16 and a["forecast_steps"] == 960
            assert np.allclose(np.diff(a["target_ticks"]) * a["md_step_ps"], .1)
            assert i not in used and str(a["initial"]) not in seen
            used.add(i)
            seen.add(str(a["initial"]))
            y = a["targets"]
            strict = bool(a["strict"])
            assert strict == (y[:217, 0].max() == 0)
            future = y[217:1177]
            assert len(future) == 960
            # First five-frame confirmation using only future frames.
            cores = [int(future[4:, 6].max() >= k) for k in (8, 15, 30)]
            pct = np.lib.stride_tricks.sliding_window_view(future[:, 0] >= 103, 5)
            yield dict(parent=i, material=r["material"], pool=r["pool"], temperature=r["T"],
                       strict=int(strict), tiny2_3=int(y[:217, 1].max() > 0),
                       pre8=int(a["pre8"]), core8=cores[0], core15=cores[1], core30=cores[2],
                       five_percent=int(pct.all(-1).any()), step_ps=.1, history_fields=16,
                       history_ps=1.6, forecast_steps=960, forecast_ps=96.0)


if __name__ == "__main__":
    records = list(count())
    assert len(records) == 270
    with (P / "training-events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    for material in ("Ni", "Al"):
        for pool in ("legacy", "within", "fresh"):
            rr = [r for r in records if r["material"] == material and r["pool"] == pool]
            strict = [r for r in rr if r["strict"]]
            print(material, pool, len(rr), "strict", len(strict),
                  {k:sum(r[k] for r in strict) for k in ("tiny2_3","core8","core15","core30","five_percent")})
