"""Evaluate the frozen physics models, with identical prefixes for both transfer directions."""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
from fibwm import timing
from fibwm.collective import restore_collective
from fibwm.train import restore
from tools.motion.fit import EVAL_JOBS, ROOT, get
from tools.information.predict import parents, Panel, measured
from tools.information.simulate import roll, read_prefix, DRAWS, CACHE
from tools.information.summary import metrics, residual_scores
from tools.information.noise import batch, rollout, summarize, residual, OBS
from tools.dynamics.evaluate import read_meters
from tools.information.native import meters as native_meters
from tools.fate.atoms import N
from ttt.meter import Meter

DATA = Path("information")
EVAL = ROOT / "eval"
CUTS = (0.01, 0.05, 0.10, 0.20, 0.50)


def first_steps(traces):
    """First out of five consecutive future frames, with explicit censoring."""
    out = []
    for cut in CUTS:
        hits = np.lib.stride_tricks.sliding_window_view(traces >= cut, 5, axis=-1).all(-1)
        out.append(np.where(hits.any(-1), hits.argmax(-1) + 1, -1))
    return np.stack(out, -1)


def files_for(group):
    result = []
    for row in group.itertuples():
        if row.material == "LJ":
            p = DATA / "lj_prefix" / row.path.name
        elif row.blind:
            p = DATA / "prefix" / row.path.name
        else:
            with np.load(Path("fate/audit") / row.path.name) as z:
                p = CACHE / (str(z["source"]) + ".npz")
        result.append(p)
    return result


def readers(source, ck, g):
    if source == "metals":
        return read_meters(ck), ["metal", "metal_spatial"]
    # Also evaluate both sources with a common, fixed measurement on the same paths.
    models = native_meters(ck)
    for k in (0, 1):
        stats = torch.load(DATA / f"readers/metal-{k}.pt", map_location="cpu", weights_only=True)
        assert not set(g.parent) & set(stats["sources"])
        head = Meter(bool(k)).cuda()
        head.load_state_dict(stats["model"])
        models.append(head.eval())
    return models, ["lj", "lj_spatial", "metal", "metal_spatial"]


def ttt(g, values, readers):
    rows = []
    with np.load(ROOT / "motion_truth.npz") as bank:
        for i, k in enumerate(g.itertuples()):
            md = bank[str(k.parent)]
            assert len(md) == 17 + k.forecast_steps
            true = first_steps(md[17:].astype(float) / N)
            for c, threshold in enumerate(CUTS):
                for m, name in enumerate(readers):
                    sim = values[i, :, m, c]
                    cap = k.forecast_steps - 4
                    assert (sim <= cap).all()
                    rows.append(
                        dict(
                            material=k.material,
                            parent=k.parent,
                            temperature=k.temperature,
                            blind=k.blind,
                            unit="tau" if k.material == "LJ" else "ps",
                            history_fields=16,
                            step=0.1,
                            history=1.6,
                            forecast_steps=k.forecast_steps,
                            horizon=k.forecast_steps * 0.1,
                            cap=cap * 0.1,
                            reader=name,
                            cut=threshold,
                            event=int(true[c] > 0),
                            time=0.1 * (true[c] if true[c] > 0 else cap),
                            predicted=(sim > 0).mean(),
                            estimate=0.1 * np.where(sim > 0, sim, cap).mean(),
                            **{f"onset_{i}": int(s) for i, s in enumerate(sim)},
                        )
                    )
    return pd.DataFrame(rows)


def forecasts(model, ck, slow, sc, source, g, steps, size):
    heads, names = readers(source, ck, g)
    files = files_for(g)
    chunks = []
    for offset in range(0, len(files), size):
        x, pitch, ids = read_prefix(files[offset : offset + size], ck, sc)
        assert ids == g.parent.iloc[offset : offset + size].tolist()
        out = roll(model, slow, heads, x, pitch, 71942 + offset, steps=steps, growth=True)
        flow = out.pop("growth").transpose(2, 3).cpu().numpy()
        assert flow.shape == (len(ids), DRAWS, len(heads), steps)
        assert np.isfinite(flow).all() and flow.min() >= 0 and flow.max() <= 1.0001
        data = {k: v.float().cpu().numpy() for k, v in out.items()}
        for name, value in data.items():
            invalid = ~np.isfinite(value).reshape(len(ids), -1).all(1)
            if invalid.any():
                raise FloatingPointError(f"Nonfinite {name} for parents {np.array(ids)[invalid]}")
        peak = np.abs(data["view"]).reshape(len(ids), -1).max(1)
        if (peak > np.finfo(np.float16).max).any():
            print(
                "FP32 required", float(peak.max()), np.array(ids)[peak > 65504].tolist(), flush=True
            )
        data["growth"] = first_steps(flow)
        chunks.append(data)
        print("PRED", offset, len(ids), steps, flush=True)
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    return data, names


def physics(model, slow, g, smoke=False):
    ids = set(g.parent)
    paths = [p for p in sorted((DATA / "check").glob("*.npz")) if int(p.stem) in ids]
    if smoke:
        paths = paths[:2]
    all_stat, grams, attrs = [], [], []
    for i in range(0, len(paths), 8):
        x, pitch, phase, rows = batch(paths[i : i + 8])
        attrs.extend(rows)
        seed = 218009 + i + 42
        sim, ref, _ = rollout(model, slow, x, pitch, phase, seed)
        for data, kind in ((sim, "sim"), (ref, "md")):
            all_stat.extend(
                summarize(
                    data,
                    rows,
                    kind=kind,
                    **timing(16, 80, unit="tau" if rows[0]["material"] == "LJ" else "ps"),
                )
            )
        gram, layout = residual(model, slow, x, pitch, seed)
        grams.append(gram.cpu().numpy())
    if smoke:
        return
    gram = np.concatenate(grams)
    meta = pd.DataFrame(attrs)
    assert np.isfinite(gram).all()
    results = []
    for m, sub in meta.groupby("material"):
        values = residual_scores(gram[sub.index], ~sub.blind.to_numpy(), layout)
        for key in OBS:
            for j, parent in enumerate(sub.parent[sub.blind]):
                results.append(
                    dict(
                        material=m,
                        parent=parent,
                        channel=key,
                        **{k: v[j] for (ch, k), v in values.items() if ch == key},
                    )
                )
    return pd.DataFrame(all_stat), pd.DataFrame(results)


def diagnostics(data, group, arm, seed):
    frames = []
    for _, g in group.groupby("material"):
        p = Panel(g.reset_index(drop=True), 30)
        measured(
            p, {k: v[g.index] for k, v in data.items() if k not in ("growth", "rates")}, arm, seed
        )
        frames.append(pd.concat(p.rows, ignore_index=True))
    raw = pd.concat(frames, ignore_index=True)
    return raw, metrics(raw)


def rates(group, data):
    r = group[["material", "parent", "temperature", "blind"]].copy()
    peak = np.abs(data["view"]).reshape(len(r), -1).max(1)
    r["peak_diagnostic"] = peak
    r["outside_fp16"] = peak > np.finfo(np.float16).max
    a = data["rates"]
    n = (a.shape[1] - 3) // 2
    assert n in (3, 4)
    for name, p in (("initial", 0), ("op", n)):
        r[name] = a[:, p : p + n].sum(1)
        for i, key in enumerate(["scalar", "angular", "memory", "motion"]):
            r[name + "_" + key] = a[:, p + i] if i < n else 0.0
    r[["env", "global_state", "global_env"]] = a[:, -3:]
    return r


@torch.inference_mode()
def run(source, arm, seed, target, smoke=False, pilot=False):
    dest = (ROOT / "pilot_eval" if pilot else EVAL) / f"{source}-{arm}-{seed}" / target
    if not smoke and (dest / "done.json").exists():
        return
    if smoke or pilot:
        d = ROOT / "fits" / f"{source}-{arm}-{seed}"
        work = d / json.loads((d / "ready.json").read_text())["attempt"]
        loc = work / "local/weights.pt"
        unit = "tau" if source == "lj" else "ps"
        model, ck = restore(loc, "cuda", unit=unit)
        slow, sc = restore_collective(work / "global/weights.pt", "cuda", loc, unit=unit)
    else:
        model, ck, slow, sc = get(source, arm, seed)
    g = parents(target == "lj")
    assert not set(g.parent) & {s["seed"] for s in ck["sources"] + sc["sources"]}
    steps = int(g.forecast_steps.iloc[0])
    assert (g.forecast_steps == steps).all()
    print("START", source, arm, target, flush=True)
    if smoke:
        physics(model, slow, g, True)
        g = g.iloc[:3]
    data, names = forecasts(model, ck, slow, sc, source, g, steps, 40)
    outputs = dict(ttt=ttt(g, data.pop("growth"), names), rates=rates(g, data))
    if smoke:
        assert len(outputs["ttt"]) == len(names) * len(CUTS) * len(g)
        print("SMOKE", target, names, data["view"].shape, flush=True)
        return
    outputs["physics"], outputs["residual"] = physics(model, slow, g)
    outputs["predictions"], outputs["scores"] = diagnostics(data, g, arm, seed)
    dest.mkdir(parents=True, exist_ok=True)
    for k, frame in outputs.items():
        frame.assign(source=source, arm=arm, seed=seed, target=target).to_csv(
            dest / (k + ".csv.gz"), index=False
        )
    meta = dict(
        source=source,
        arm=arm,
        fit=seed,
        epoch=ck.get("epochs_completed"),
        phase=ck.get("phase"),
        selection="dev" if arm.endswith("_dev") else "final",
        target=target,
        draws=DRAWS,
        parents=len(g),
        network_unit=ck["time_unit"],
        **timing(16, steps, unit="tau" if target == "lj" else "ps"),
    )
    (dest / "done.tmp").write_text(json.dumps(meta))
    (dest / "done.tmp").replace(dest / "done.json")
    print("READY", dest, flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.23)
    if sys.argv[1] == "smoke":
        for src, target in (("metals", "lj"), ("lj", "metals")):
            run(src, "signed_loss", 42, target, True)
    elif sys.argv[1] == "pilot":
        src = sys.argv[2]
        run(src, "signed_loss", 42, src, pilot=True)
    else:
        run(*EVAL_JOBS[int(sys.argv[1])], sys.argv[2])
