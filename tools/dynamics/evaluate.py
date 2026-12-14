"""Evaluate without conditioning on a future field, temperature, or event label."""

from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch

from fibwm import timing
from fibwm.data import load
from fibwm.train import restore
from fibwm.collective import restore_collective
from fibwm.simulate import simulate, validate_test
from ttt.meter import restore_meter
from tools.rate.edge_run import records, targets
from tools.rate.evaluate import geo_of, readouts
from tools.fate.restart import batches, prefix, evaluate, N
from tools.fate.summarize import band as branch, NAMES
from tools.fate.stages import events
from tools.dynamics.fit import ROOT, files, configuration, parts


def restore_pair(tag, seed):
    loc, weights = files(tag, seed)
    model, ck = restore(loc, "cuda")
    slow, sc = restore_collective(weights, "cuda", loc)
    assert model.cfg == configuration(tag)[0] and ck["seed"] == sc["seed"] == seed
    assert (ck["trained_steps"], ck["step_ps"], sc["step_ps"]) == (80, 0.1, 0.1)
    assert bool(sc.get("rolling_minimum")) == parts(tag)[1]
    return model, ck, slow, sc


def read_meters(ck):
    return [
        restore_meter(p, ck["sources"], "cuda") for p in ("study/meter-joint.pt", "rate/spatial.pt")
    ]


def save(table, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)


def simulate_batch(model, slow, meters, x, attrs, n, draws, key, keep_map):
    pitch, geo = geo_of(attrs)
    stats = {}
    predictions = []
    rates = []
    for y, initial, env, bits in simulate(
        model,
        x,
        pitch,
        n,
        draws=draws,
        chunk=16,
        collective=slow,
        collective_rates=stats,
        collective_seed=key,
    ):
        maps = readouts(y, N, geo, meters)
        if keep_map:
            predictions.append(torch.stack([m[..., 1] for m in maps], dim=-2))
        else:
            predictions.append(torch.stack([m.sum(-2) for m in maps], dim=-2) / N)
        rates.append(bits)
    op = torch.cat(rates, 2)
    if not torch.isfinite(op).all() or op.min() < -1.0e-5:
        raise FloatingPointError("Nonfinite rate")
    if model.cfg.allocation == "flat" and op.sum(-1).max() > model.cfg.bits + 0.001:
        raise AssertionError("Hard budget exceeded")
    stats.update(
        state_bpc=initial.sum(-1),
        state_memory=initial[..., 2],
        env_bits=env,
        op_bpc=op.sum(-1).mean(2),
        op_memory=op[..., 2].mean(2),
    )
    stats = {k: v.mean(1).cpu().numpy() for k, v in stats.items()}
    y = torch.cat(predictions, 2).cpu().numpy()
    assert y.shape[:3] == (len(x), draws, n) and np.isfinite(y).all()
    return y, [{k: v[j] for k, v in stats.items()} for j in range(len(x))], geo


def matched(pair, tag, seed):
    model, ck, slow, sc = pair
    meters = read_meters(ck)
    torch.manual_seed(13057)
    rows = []
    for i, paths in enumerate(batches()):
        x, attrs = prefix(paths, ck, sc)
        pred, bits, geo = simulate_batch(model, slow, meters, x, attrs, 80, 8, 91781 + i, True)
        truth = []
        for p in paths:
            with np.load(p.with_name(p.name.replace("_prefix", "_truth"))) as z:
                truth.append(z["fields"])
        t = torch.as_tensor(np.stack(truth), device="cuda").float()
        obs = torch.stack([f[..., 1] for f in readouts(t, N, geo, meters)], dim=-2).cpu().numpy()
        for f, m, r, rate in zip(paths, pred, obs, bits):
            for row in evaluate(f, m, r, seed, tag):
                if row["mode"] == tag:
                    rows.append(dict(**row, **rate))
    d = pd.DataFrame(rows)
    assert len(d) == 198 * 8 * 2
    if tag == "base":
        previous = pd.read_csv("fate/report/restarts.csv.gz")
        ref = previous[(previous["mode"] == "base") & (previous.fit == seed)]
        np.testing.assert_array_equal(
            d[["parent", "draw", "reach10", "below5"]], ref[["parent", "draw", "reach10", "below5"]]
        )
        np.testing.assert_allclose(d.pct80, ref.pct80, atol=2.0e-5)
    return d


def long_inputs():
    bank = defaultdict(list)
    for group in ("metal", "interior"):
        for (mat, count, side), paths in records(group).items():
            if mat in ("Ni", "Al"):
                assert count == N
                bank[mat, side].extend(paths)
    assert sum(map(len, bank.values())) == 160
    return bank


def long_runs(pair, tag, seed):
    model, ck, slow, sc = pair
    meters = read_meters(ck)
    torch.manual_seed(93713)
    rows = []
    draws = 4
    idx = 0
    for (mat, side), paths in sorted(long_inputs().items()):
        n = 1984 if mat == "Ni" else 984
        for start in range(0, len(paths), 40):
            batch = paths[start : start + 40]
            items = [load(p) for p, _ in batch]
            attrs = [a for _, a, _ in items]
            for a in attrs:
                validate_test(a, ck)
                assert a["seed"] not in {s["seed"] for s in sc["sources"]}
                assert a["forecast_steps"] == 0 and a["history_fields"] == 16
            x = torch.as_tensor(np.stack([v[0] for v, _, _ in items]), device="cuda").float()
            y, bits, _ = simulate_batch(model, slow, meters, x, attrs, n, draws, 91731 + idx, False)
            for i, ((_, raw), (_, a, t)) in enumerate(zip(batch, items)):
                temp, _, truth = targets(raw, a, t[0], n)
                label = events(np.stack([np.zeros(n), truth, np.zeros(n), np.zeros(n)], axis=1))
                for draw in range(draws):
                    for j, name in enumerate(NAMES):
                        rows.append(
                            dict(
                                parent=a["seed"],
                                temperature=temp,
                                material=mat,
                                band=branch(mat, temp),
                                mode=tag,
                                fit=seed,
                                meter=name,
                                draw=draw,
                                **timing(16, n),
                                md5=label["t5"],
                                md10=label["t10"],
                                **events(y[i, draw, :, j]),
                                **bits[i],
                            )
                        )
            idx += 1
            print("BATCH", mat, idx, time.strftime("%T"), flush=True)
    d = pd.DataFrame(rows)
    assert len(d) == 160 * draws * 2 and d.parent.nunique() == 160
    return d


@torch.inference_mode()
def run(tag, seed, stages):
    todo = [(s, ROOT / s / f"{tag}-{seed}.csv.gz") for s in stages]
    if all(p.is_file() for _, p in todo):
        return
    pair = restore_pair(tag, seed)
    for key, path in todo:
        if path.is_file():
            continue
        if key == "probes":
            from tools.dynamics.probe import probes

            result = probes(pair, tag, seed)
        else:
            result = {"long": long_runs, "matched": matched}[key](pair, tag, seed)
        save(result, path)
        print("DONE", key, tag, seed, len(result), time.strftime("%T"), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.35)
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
