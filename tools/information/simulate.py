"""Only histories enter free runs. Atomic targets and split labels are kept out."""

from pathlib import Path
import sys
import time
import numpy as np
import torch
from fibwm import timing
from fibwm.collective import measure
from fibwm.simulate import rate_vector
from tools.dynamics.evaluate import read_meters
from tools.dynamics.histories import CACHE
from tools.fate.atoms import save, N
from tools.information.fit import ROOT, SEEDS, AUDIT, MODES, paths, pair

LAGS = (0, 16, 80, 320)
STEPS = 960
DRAWS = 4
BATCH = 40


def fields(x, model):
    v = model.normalize(x)
    return torch.cat((v[..., :4].flatten(-2), model.encoder.invariants(v[..., 4:].unbind(-2))), -1)


def codes(z, model):
    s, e, m, *_ = z.split(model.cfg.layout, -1)
    return torch.cat([s, model.encoder.invariants((e, m))], -1)


def read_prefix(files, ck, sc):
    x, p, parents = [], [], []
    forbidden = {a["seed"] for a in ck["sources"] + sc["sources"]}
    for f in files:
        with np.load(f) as z:
            parents.append(int(z["parent"]))
            assert parents[-1] not in forbidden
            x.append(z["start"])
            p.append(float(z["pitch"]))
    assert all(v.shape == (16, 512, 2, 44) for v in x)
    return (
        torch.tensor(np.stack(x), device="cuda", dtype=torch.float32),
        torch.tensor(p, device="cuda"),
        parents,
    )


def summaries(maps):
    # [parent,draw,time,sphere], predicted mass in groups >=30 from a frozen meter.
    total = maps.sum(-1)
    stable = (total >= 30).unfold(2, 5, 1).all(-1)
    hit = stable.any(-1)
    index = stable.byte().argmax(-1)
    cap = stable.shape[2]
    first = torch.where(hit, index + 1, cap + 1)
    # A fallback for censored draws. Always use their own highest moving average.
    peak = total.unfold(2, 5, 1).mean(-1).argmax(-1)
    frame = torch.where(hit, index, peak)
    j = frame[:, :, None] + torch.arange(5, device=maps.device)
    site = maps.gather(2, j[..., None].expand(-1, -1, -1, maps.shape[-1])).mean(2)
    where = site / site.sum(-1, keepdim=True).clamp_min(1.0e-10)
    detail = torch.stack(
        [
            first.float(),
            hit.float(),
            total.mean(-1),
            total.amax(-1),
            (first <= 80).float(),
            (first <= 320).float(),
            total[:, :, :80].mean(-1),
            total[:, :, :320].mean(-1),
        ],
        -1,
    )
    signals = torch.stack(
        [
            where,
            site,
            maps.mean(2),
            maps[:, :, :80].mean(2),
            maps[:, :, :320].mean(2),
            maps.amax(2),
        ],
        -1,
    )
    return detail, signals


def roll(model, slow, meters, x, pitch, key, steps=STEPS, *, growth=False):
    b = len(x)
    torch.manual_seed(key)
    hist = x.repeat_interleave(DRAWS, 0)
    state, initial, env = model.initialize(hist, pitch.repeat_interleave(DRAWS))
    if slow is None:
        drive = None
        gb = ge = torch.zeros_like(env)
        stat = state.env
    else:
        with torch.random.fork_rng(devices=[x.device]):
            torch.cuda.manual_seed(key + 7531)
            global0, gb, ge = slow.initialize(measure(hist))
            moments, _ = slow.advance(global0, steps)
            drive = slow.drive(moments)
        stat = torch.cat((state.env, global0.base, global0.origin, global0.velocity), -1)
    stat = stat.unflatten(0, (b, DRAWS))
    obs, context = [], []

    def record():
        # One noisy sample and an ensemble summary, kept as separate controls.
        views = torch.stack([codes(state.z, model), fields(model.decode(state), model)], 1)
        views = views.unflatten(0, (b, DRAWS))
        obs.append(torch.stack([views[:, 0], views.mean(1)], 1))
        context.append(torch.stack([stat[:, 0], stat.mean(1)], 1))

    record()
    all_mass = [[], []]
    fraction = []
    bits = []
    # Decode in chunks to keep memory bounded. All local steps use the same dt.
    for start in range(0, steps, 16):
        items = []
        for j in range(start, min(steps, start + 16)):
            state, rate = model.step(state, driving=drive[:, j] if drive is not None else None)
            bits.append(rate_vector(rate))
            items.append(state.z)
        if start + 16 in LAGS:
            record()
        y = model.decode(state._replace(z=torch.stack(items, 1)))
        chunk = []
        for k, meter in enumerate(meters):
            r = meter(y, N, state.geometry if k % 2 else None)
            if k < 2:
                all_mass[k].append(r[..., 2])
            if growth:
                chunk.append(r[..., 1].sum(-1) / N)
        if growth:
            fraction.append(torch.stack(chunk, -1))
    op = torch.stack(bits, 1)
    if model.cfg.allocation in ("flat", "channel"):
        assert op.sum(-1).max() <= model.cfg.bits + 0.001

    def average(z):
        return z.unflatten(0, (b, DRAWS)).mean(1)

    meta = torch.cat(
        [
            average(rate_vector(initial)),
            average(op.mean(1)),
            average(torch.stack([env, gb, ge], 1)),
        ],
        1,
    )
    # The TTT evaluation consumes these tensors in memory. Squared angular
    # invariants can exceed the FP16 limit even with finite simulation states.
    view = torch.stack(obs, 2)
    data = dict(view=view if growth else view.half(), context=context[0], rates=meta)
    if growth:
        data["growth"] = torch.cat(fraction, 1).unflatten(0, (b, DRAWS))
    for k, maps in enumerate(all_mass):
        d, l = summaries(torch.cat(maps, 1).unflatten(0, (b, DRAWS)))
        data["events" + str(k)] = d
        data["site" + str(k)] = l
    return data


@torch.inference_mode()
def run(tag, seed, blind):
    lj = blind == 2
    files = sorted(
        (ROOT / "lj_prefix" if lj else ROOT / "prefix" if blind else CACHE).glob("*.npz")
    )
    assert len(files) == (320 if lj else 104 if blind else 160)
    steps = 600 if lj else STEPS
    batch_size = 64 if lj else BATCH
    todo = []
    for j in range(0, len(files), batch_size):
        dest = ROOT / "samples" / f"{tag}-{seed}-{blind}-{j}.npz"
        if not dest.exists():
            todo.append((j, dest))
    if not todo:
        return
    if tag in MODES:
        for i in range(250):
            if paths(tag, seed)[1].exists():
                break
            time.sleep(4)
    native = tag.startswith("native")
    if native:
        from tools.information import native as local

        assert lj
        for _ in range(600):
            if (
                local.local_paths(tag, seed)[1].exists()
                and (local.LJ / "meter-1.pt").exists()
                and (local.LJ / "meter-0.pt").exists()
            ):
                break
            time.sleep(5)
        model, ck, slow, sc = local.get(tag, seed)
    else:
        model, ck, slow, sc = pair(tag, seed)
    assert slow.feedback is not None
    meters = local.meters(ck) if native else read_meters(ck)
    for j, dest in todo:
        x, pitch, parents = read_prefix(files[j : j + batch_size], ck, sc)
        data = roll(model, slow, meters, x, pitch, 139811 + blind * 1251 + j, steps)
        out = {k: v.cpu().numpy() for k, v in data.items()}
        assert all(np.isfinite(v).all() for v in out.values())
        unit = "tau" if lj else "ps"
        save(
            dest,
            parent=parents,
            mode=tag,
            fit=seed,
            cohort=blind,
            **out,
            lags=LAGS,
            **{"lag_" + unit: np.array(LAGS) * 0.1},
            draws=DRAWS,
            network_unit="tau" if native else "ps",
            **timing(16, steps, unit=unit),
        )
        print("SAMPLE", dest, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.34)
    batch, index, count = map(int, sys.argv[1:4])
    jobs = [(t, s) for t in (sys.argv[4:] or AUDIT) for s in SEEDS]
    for name, s in jobs[index::count]:
        run(name, s, batch)
    print("END", flush=True)
