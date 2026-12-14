"""Cross-fitted spatial probes of pre-order. The frozen simulator sees histories only."""

import sys
import json
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from fibwm import timing
from fibwm.simulate import simulate
from tools.dynamics.histories import CACHE
from tools.dynamics.precursor import OUT
from tools.dynamics.evaluate import restore_pair, save
from tools.dynamics.fit import ROOT, SEEDS
from tools.fate.atoms import ROOT as MD


def auc(score, pos, neg):
    # Draw independently from both mass distributions. Give half credit for ties.
    pos, neg = pos.clip(min=0), neg.clip(min=0)
    if pos.sum() < 0.5 or neg.sum() < 0.5:
        return np.nan
    _, inverse = np.unique(score, return_inverse=True)
    a = np.bincount(inverse, weights=pos)
    b = np.bincount(inverse, weights=neg)
    return (a @ (np.cumsum(b) - 0.5 * b)) / (a.sum() * b.sum())


def fit_stats(x, pos, eligible):
    w = eligible.astype(float)
    x = x.astype(float)
    # One intercept per frame. Never use a test frame to fit the direction.
    x = x - (w @ x) / max(1.0, w.sum())
    return x.T @ (x * w[:, None]), x.T @ pos, w.sum()


def ridge(stats):
    gram, rhs, n = (np.sum(a, axis=0) for a in zip(*stats))
    assert n > 0
    return np.linalg.solve(gram + 0.01 * np.diag(gram.diagonal().clip(min=1.0e-10)), rhs)


def split_files():
    files = sorted(CACHE.glob("*.npz"))
    assert len(files) == 160
    frames = []
    for p in files:
        with np.load(p) as z:
            for stage in ("start", "lead", "core"):
                if stage in z.files:
                    frames.append((p, stage))
    return frames


def labels(frames):
    rows = []
    for p, point in frames:
        with np.load(OUT / p.name) as z, np.load(MD / "extra" / p.name) as a:
            assert z["parent"] == a["parent"]
            mass = z[point + "_mass"].T.astype(float)
            assert abs(mass[6].sum() - 2048) < 1.0e-3
            event = json.loads(str(z["marks"]))[point]
            with np.load(MD / "front" / p.name) as front:
                assert front["parent"] == z["parent"]
                tau = int(front["event"])
                early = front["start"].T.astype(float)
            rows.append(
                dict(
                    point=point,
                    material=str(z["material"]),
                    temperature=float(z["temperature"]),
                    event=tau,
                    parent=int(z["parent"]),
                    fold=int(p.stem[-2:]) % 4,
                    mass=mass,
                    time=event,
                    aux=early if point == "start" else a[point].T.astype(float),
                )
            )
    assert len({r["parent"] for r in rows}) == 160
    return rows


def extract(pair, frames):
    model, ck, slow, sc = pair
    forbidden = {a["seed"] for a in ck["sources"] + sc["sources"]}

    def field_features(x):
        x = model.normalize(x)
        inv = model.encoder.invariants(x[..., 4:].unbind(-2))
        return torch.cat([x[..., :4].flatten(-2), inv], -1)

    records = []
    for start in range(0, len(frames), 20):
        batch = frames[start : start + 20]
        prefix = []
        pitches = []
        for p, point in batch:
            with np.load(p) as z:
                assert int(z["parent"]) not in forbidden
                prefix.append(z[point])
                pitches.append(z["pitch"])
        x = torch.tensor(np.stack(prefix), device="cuda", dtype=torch.float32)
        pitch = torch.tensor(np.asarray(pitches), device=x.device, dtype=x.dtype)
        torch.manual_seed(26137 + start)
        state, _, _ = model.initialize(x, pitch)
        s, e, m = state.z.split(model.cfg.layout, -1)
        raw = field_features(x[:, -1])
        sets = dict(
            raw=raw,
            scalar=raw[..., :8],
            fast=torch.cat([s, model.encoder.power(e)], -1),
            latent=torch.cat([s, model.encoder.invariants((e, m))], -1),
            decode=field_features(model.decode(state)),
        )
        leads = [i for i, (_, point) in enumerate(batch) if point == "lead"]
        if leads:
            pred, _, _, _ = next(
                simulate(
                    model,
                    x[leads],
                    pitch[leads],
                    16,
                    draws=4,
                    chunk=16,
                    collective=slow,
                    collective_seed=32893 + start,
                )
            )
            forecasts = field_features(pred[:, :, -1]).cpu().numpy()
        values = {k: v.cpu().numpy() for k, v in sets.items()}
        for i in range(len(batch)):
            r = {k: v[i] for k, v in values.items()}
            if i in leads:
                r["pred"] = forecasts[leads.index(i)]
            assert all(np.isfinite(v).all() for v in r.values())
            records.append(r)
    return records


def assess(rows, feats, initial_only=True):
    result = []
    info = ["parent", "material", "temperature", "point", "time", "fold", "event"]
    index = {(r["parent"], r["point"]): i for i, r in enumerate(rows)}
    for pop, col, base in (("liquid", 2, 0), ("remote", 5, 1), ("masked", 3, 0)):
        for key in ["oracle", "scalar", "raw", "fast", "latent", "decode"]:
            stats = defaultdict(list)
            if key != "oracle":
                for r, f in zip(rows, feats):
                    if initial_only and r["point"] != "start":
                        continue
                    stats[r["material"], r["fold"]].append(
                        fit_stats(f[key], r["mass"][col], r["mass"][base])
                    )
                coefs = {
                    (m, h): ridge(
                        [s for (mm, hh), g in stats.items() if mm == m and hh != h for s in g]
                    )
                    for m, h in stats
                }
            for i, r in enumerate(rows):
                pos, eligible = r["mass"][[col, base]]
                if key == "oracle":
                    score = pos / eligible.clip(min=1.0e-8)
                else:
                    w = coefs[r["material"], r["fold"]]
                    score = feats[i][key] @ w

                def collect(k, v, source):
                    attrs = {t: r[t] for t in info}
                    a = auc(v, pos, eligible - pos)
                    out = dict(
                        **attrs,
                        signal=pop,
                        code=k,
                        auc=a,
                        source=source,
                        positives=pos.sum(),
                        eligible=eligible.sum(),
                        **timing(16, 16 if source != "current" else 0),
                    )
                    if r["point"] in ("start", "lead") and r["event"] > r["time"]:
                        hit = r["aux"][base]
                        out["site"] = auc(v, hit, eligible - hit)
                        out["atoms"] = hit.sum()
                        out["site_steps"] = r["event"] - r["time"]
                        out["site_ps"] = out["site_steps"] * 0.1
                    if r["point"] == "core" and base == 0:
                        near, far, _, _ = r["aux"]
                        out["shell"] = auc(v, near, far)
                    result.append(out)

                collect(key, score, "current")
                if r["point"] == "core" and (r["parent"], "lead") in index:
                    j = index[r["parent"], "lead"]
                    if key in ("raw", "decode", "latent"):
                        collect(key, feats[j][key] @ w, "copy")
                    if key == "decode":
                        for draw, v in enumerate(feats[j]["pred"]):
                            collect(key, v @ w, "rollout")
                            result[-1]["draw"] = draw
                        collect(key, feats[j]["pred"].mean(0) @ w, "ensemble")
    return pd.DataFrame(result)


@torch.inference_mode()
def run():
    frames = split_files()
    truth = labels(frames)
    for name in sys.argv[1:]:
        for seed in SEEDS:
            dest = ROOT / "maps_blind" / f"{name}-{seed}.csv.gz"
            if dest.exists():
                continue
            feats = extract(restore_pair(name, seed), frames)
            result = assess(truth, feats)
            save(result.assign(mode=name, fit=seed), dest)
            sensitivity = ROOT / "maps" / dest.name
            if not sensitivity.exists():
                save(assess(truth, feats, False).assign(mode=name, fit=seed), sensitivity)
            print("MAP", name, seed, len(result), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    run()
