"""Matched 8 ps forecasts. Simulator sees the selected prefix only. PTM center used post hoc."""

from collections import defaultdict
import sys
import pandas as pd
import numpy as np
import torch
from fibwm import timing
from fibwm.data import check_clock
from fibwm.train import restore
from fibwm.simulate import simulate, validate_test
from fibwm.collective import restore_collective
from fibwm.fields import PITCH
from ttt.meter import restore_meter
from tools.rate.train import paths, FITS
from tools.rate.evaluate import geo_of, readouts
from tools.fate.origins import ROOT, LAGS, N
from tools.fate.stages import first
from tools.fate.summarize import band, OUT, NAMES


def batches():
    groups = defaultdict(list)
    paths = sorted((ROOT / "starts").glob("*/done.npz"))
    assert len(paths) == 160
    for p in paths:
        files = sorted(p.parent.glob("*_prefix.npz"))
        with np.load(p) as a:
            assert len(files) == int(a["complete"])
        for f in files:
            with np.load(f) as z:
                assert all(z[k] == v for k, v in timing(16, 80).items())
                groups[int(z["side"])].append(f)
    for files in groups.values():
        for i in range(0, len(files), 12):
            yield files[i : i + 12]


def prefix(files, ck, sc):
    x, attrs = [], []
    for p in files:
        with np.load(p) as a:
            check_clock(a["ticks"], a["md_step_ps"])
            assert a["ticks"].shape == (17,) and a["history"].shape == (
                16,
                int(a["side"]) ** 3,
                2,
                44,
            )
            meta = dict(
                seed=int(a["parent"]),
                split=str(a["split"]),
                history_fields=16,
                target_pitch=PITCH,
                pitch_r0=float(a["pitch_r0"]),
                side=int(a["side"]),
            )
            validate_test(meta, ck)
            assert meta["seed"] not in {s["seed"] for s in sc["sources"]}
            x.append(a["history"])
            attrs.append(meta)
    return torch.as_tensor(np.stack(x), device="cuda").float(), attrs


def score(y, local, kind, name, seed, draw, meta):
    r = dict(**meta, mode=kind, meter=name, fit=seed, draw=draw)
    assert (
        len(y) == 80 and local.shape == (4, 2) and np.isfinite(y).all() and np.isfinite(local).all()
    )
    for key, mask in zip(("reach5", "reach10", "below5"), (y >= 0.05, y >= 0.1, y < 0.05)):
        r[key] = int(first(mask) >= 0)
    for j, k in enumerate(LAGS):
        r[f"site{k}"], r[f"far{k}"] = local[j]
        r[f"excess{k}"] = local[j, 0] - local[j, 1]
        if k:
            r[f"pct{k}"] = 100 * y[k - 1]
    return r


def evaluate(file, free, obs, fit, tag):
    results = []
    name = file.stem.split("_")[0]
    with (
        np.load(file) as h,
        np.load(file.with_name(name + "_truth.npz")) as z,
        np.load(ROOT / "real" / (file.parent.name + ".npz")) as truth,
    ):
        t = int(z["origin"])
        assert t == h["origin"] and z["parent"] == h["parent"] == truth["parent"]
        check_clock(z["ticks"], z["md_step_ps"])
        np.testing.assert_array_equal(z["ticks"][:17], h["ticks"])
        np.testing.assert_array_equal(truth["ticks"][t - 16 : t + 81], z["ticks"])
        np.testing.assert_array_equal(z["mass"], truth["truth"][t - 4 : t + 81])
        np.testing.assert_array_equal(h["history"][-1], z["fields"][0])
        assert z["lags"].tolist() == list(LAGS)
        mat, temp = str(z["material"]), float(z["temperature"])
        meta = dict(
            material=mat,
            temperature=temp,
            parent=int(z["parent"]),
            landmark=name,
            band=band(mat, temp),
            start_frame=t - 16,
            start_ps=(t - 16) * 0.1,
            initial_n=int(z["count"]),
            initial_pct=100 * z["mass"][4] / N,
            **timing(16, 80),
            **{f"core{k}": s for k, s in zip(LAGS, z["share"])},
        )
        mask = z["region"].astype(float)
        if fit == FITS[0]:
            results.append(score(z["mass"][5:] / N, z["exact"], "md", "PTM", 0, 0, meta))
        for j, meter in enumerate(NAMES):
            real = truth["flow"][t : t + 80, j, 1]
            maps = obs[:, j]
            np.testing.assert_allclose(
                maps[1:].sum(-1) / N, real[np.array(LAGS[1:]) - 1], atol=2.0e-6, rtol=0
            )
            loc = maps @ mask.T
            if fit == FITS[0]:
                results.append(score(real, loc, "read", meter, 0, 0, meta))
            for draw, v in enumerate(free):
                times = v[:, j].sum(-1) / N
                site = np.vstack([loc[0], v[np.array(LAGS[1:]) - 1, j] @ mask.T])
                results.append(score(times, site, tag, meter, fit, draw, meta))
    return results


@torch.inference_mode()
def run(tag="base"):
    assert tag in ("base", "time16", "flat16", "thermal16", "local")
    rows = []
    for seed in FITS[:3]:
        loc, weights = paths("base" if tag == "local" else tag, seed)
        model, ck = restore(loc, "cuda")
        slow, sc = restore_collective(weights, "cuda", loc)
        meters = [
            restore_meter(p, ck["sources"], "cuda")
            for p in ("study/meter-joint.pt", "rate/spatial.pt")
        ]
        torch.manual_seed(13057)
        for i, files in enumerate(batches()):
            x, attrs = prefix(files, ck, sc)
            pitch, geo = geo_of(attrs)

            def maps(v):
                return torch.stack([f[..., 1] for f in readouts(v, N, geo, meters)], dim=-2)

            steps = []
            for y, *_ in simulate(
                model,
                x,
                pitch,
                80,
                draws=8,
                chunk=16,
                collective=None if tag == "local" else slow,
                collective_seed=91781 + i,
            ):
                steps.append(maps(y))
            pred = torch.cat(steps, dim=2).cpu().numpy()
            # Future reference fields and PTM sites are read only after free generation.
            truth = []
            for p in files:
                with np.load(p.with_name(p.name.replace("_prefix", "_truth"))) as z:
                    truth.append(z["fields"])
            obs = maps(torch.as_tensor(np.stack(truth), device="cuda").float()).cpu().numpy()
            for f, m, r in zip(files, pred, obs):
                rows.extend(evaluate(f, m, r, seed, tag))
            print(seed, i, len(rows), flush=True)
    d = pd.DataFrame(rows)
    assert not d.duplicated(["parent", "landmark", "mode", "meter", "fit", "draw"]).any()
    assert (d.groupby(["parent", "landmark"]).size() == 51).all()
    OUT.mkdir(exist_ok=True, parents=True)
    suffix = "" if tag == "base" else "_" + tag
    d.to_csv(OUT / f"restarts{suffix}.csv.gz", index=False)
    cols = [
        "reach5",
        "reach10",
        "below5",
        "initial_pct",
        "pct4",
        "pct16",
        "pct80",
        "site0",
        "excess0",
        "excess4",
        "excess16",
        "excess80",
        "core4",
        "core16",
        "core80",
    ]
    g = d.groupby(["material", "band", "landmark", "mode", "meter"])
    g[cols].mean().assign(parents=g.parent.nunique()).to_csv(
        OUT / f"restart_branches{suffix}.csv", float_format="%.8g"
    )
    print("END", len(d), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for tag in sys.argv[1:] or ["base"]:
        run(tag)
