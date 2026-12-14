"""Audit paid orientation during interruptions and tempo on an LJ reduced-time control."""

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cosine_similarity
from fibwm import timing
from fibwm.codes import DIMS
from fibwm.data import check_clock
from fibwm.simulate import simulate
from tools.fate.atoms import ROOT


def turn_memory(state, cfg):
    # A physical pi rotation around z in the real harmonic basis. No change of norm,
    # scalar or environment. Public intervention on the already sampled state.
    s, e, m = state.z.split(cfg.layout, -1)
    signs = m.new_tensor([(-1.0) ** j for n in DIMS for j in range(-(n // 2), n // 2 + 1)])
    return state._replace(z=torch.cat((s, e, m * signs), -1))


def q6(fields):
    return fields[..., 1, 28:41]


def pooling(values, w):
    return torch.einsum("bp,b...pc->b...c", w, values)


def cosine(a, b):
    return cosine_similarity(a, b, dim=-1, eps=1.0e-7)


class Tap:
    def __init__(self, model, weights, draws, rotate):
        self.model = model
        self.decode = model.decode
        self.w = weights
        self.draws = draws
        self.rotate = rotate
        self.fast, self.memory, self.speed = [], [], []

    def capture(self, state):
        z = state.z.unflatten(0, (-1, self.draws))
        _, e, m = z.split(self.model.cfg.layout, -1)
        self.fast.append(pooling(e[..., 24:37], self.w))
        self.memory.append(pooling(m[..., 24:37], self.w))
        self.speed.append(pooling(self.model.operator.log_tempo(z).exp(), self.w).squeeze(-1))

    def initialize(self, *args, **kw):
        state, bits, env = self.model.initialize(*args, **kw)
        if self.rotate:
            state = turn_memory(state, self.model.cfg)
        self.capture(state)
        return state, bits, env

    def step(self, *args, **kw):
        state, bits = self.model.step(*args, **kw)
        self.capture(state)
        return state, bits


def inputs(files, ck, sc, lj):
    data = []
    for p in files:
        with np.load(p) as z:
            assert z["split"] == "test" and int(z["parent"]) not in {
                a["seed"] for a in ck["sources"] + sc["sources"]
            }
            assert z["history_fields"] == 16 and z["history"].shape[0] == 16
            if lj:
                assert z["material"] == "LJ" and z["step_tau"] == 0.1 and z["forecast_steps"] == 80
                np.testing.assert_array_equal(z["ticks"], 3100 + 25 * np.arange(97))
            else:
                assert z["material"] in ("Ni", "Al") and z["ticks"].shape == (33,)
                check_clock(z["ticks"], z["md_step_ps"])
                assert all(z[k] == v for k, v in timing(16, 16).items())
            keep = ["material", "temperature", "parent"] + (
                [] if lj else ["returned", "gap", "frame", "start_size"]
            )
            attrs = {k: z[k].item() for k in keep}
            data.append(
                (
                    z["history"],
                    z["observed"],
                    float(z["pitch_r0"]),
                    None if lj else z["weight"],
                    attrs,
                )
            )

    def stack(k):
        return torch.as_tensor(np.asarray([d[k] for d in data]), device="cuda", dtype=torch.float32)

    return stack(0), stack(1), stack(2), None if lj else stack(3), [d[-1] for d in data]


def interruptions(pair, files, key):
    model, ck, slow, sc = pair
    x, y, pitch, w, attrs = inputs(files, ck, sc, False)
    torch.testing.assert_close(w.sum(-1), torch.ones_like(w[:, 0]))
    start = pooling(q6(x[:, -1]), w)
    target = pooling(q6(y), w)
    gap = torch.tensor([v["gap"] for v in attrs], device=x.device)
    batch = torch.arange(len(files), device=x.device)
    out = {}
    for name in ("real", "turn"):
        torch.manual_seed(key)
        tap = Tap(model, w, 4, name == "turn")
        pred, initial, _, rates = next(
            simulate(
                tap, x, pitch, 16, draws=4, chunk=16, collective=slow, collective_seed=key + 1957
            )
        )
        decoded = pooling(q6(pred), w)
        fast = torch.stack(tap.fast, 1)
        memory = torch.stack(tap.memory, 1)
        rate = rates.sum(-1).mean((1, 2))
        if model.cfg.allocation == "flat":
            assert rates.sum(-1).max() <= 16.001
        if name == "real":
            out.update(
                initial=initial.sum(-1).mean(1),
                initial_mem=initial[..., 2].mean(1),
                tempo=torch.stack(tap.speed, 1)[:, :16].mean((1, 2)),
                op_mem=rates[..., 2].mean((1, 2)),
                m0=cosine(memory[:, 0], start[:, None]).mean(1),
                m_gap=cosine(memory[batch, gap], start[:, None]).mean(1),
                m16=cosine(memory[:, 16], start[:, None]).mean(1),
                e16=cosine(fast[:, 16], start[:, None]).mean(1),
                md_gap=cosine(start, target[:, 0]),
                persistence=cosine(start, target[:, 1]),
                sim_gap=cosine(decoded[batch, :, gap - 1], target[:, 0, None]).mean(1),
            )
        out[name + "_op"] = rate
        out[name + "_future"] = cosine(decoded[:, :, -1], target[:, 1, None]).mean(1)
        out[name + "_start"] = cosine(decoded[:, :, -1], start[:, None]).mean(1)
    values = torch.stack(list(out.values()), 1).cpu().numpy()
    assert np.isfinite(values).all()
    return [dict(**a, **dict(zip(out, v)), **timing(16, 16)) for a, v in zip(attrs, values)]


def reduced(pair, files, key):
    # Fixed network transfer by frame number only. Keep both time conventions explicit.
    model, ck, slow, sc = pair
    x, y, pitch, _, attrs = inputs(files, ck, sc, True)
    torch.manual_seed(key)
    tempo = []

    class Clock:
        decode = model.decode
        initialize = model.initialize

        def step(self, state, **kw):
            tempo.append(model.operator.log_tempo(state.z).exp().mean((1, 2)))
            return model.step(state, **kw)

    q = q6(x[:, -1])
    out = {}
    for i, (pred, _, _, _) in enumerate(
        simulate(
            Clock(), x, pitch, 80, draws=4, chunk=16, collective=slow, collective_seed=key + 1957
        )
    ):
        for j, k in enumerate((4, 16, 80)):
            if i * 16 < k <= (i + 1) * 16:
                ref = q6(y[:, j])
                h = q6(pred[:, :, k - i * 16 - 1])
                out[f"md{k}"] = cosine(q, ref).mean(1)
                out[f"retained{k}"] = cosine(q[:, None], h).mean((1, 2))
                out[f"future{k}"] = cosine(ref[:, None], h).mean((1, 2))
    t = torch.stack(tempo, 1).view(len(x), 4, 80)
    out.update(tempo=t.mean((1, 2)), tempo0=t[:, :, 0].mean(1), tempo80=t[:, :, -1].mean(1))
    values = torch.stack(list(out.values()), 1).cpu().numpy()
    assert np.isfinite(values).all()
    return [
        dict(
            **a,
            **dict(zip(out, v)),
            history_fields=16,
            history_tau=1.6,
            forecast_steps=80,
            forecast_tau=8.0,
            step_tau=0.1,
            network_step_ps=0.1,
        )
        for a, v in zip(attrs, values)
    ]


def probes(pair, tag, seed):
    rows = []
    for name, n, fn in [("interruptions", 154, interruptions), ("mobility", 64, reduced)]:
        files = sorted((ROOT / name).glob("*.npz"))
        assert len(files) == n
        for i in range(0, n, 32):
            rows.extend(fn(pair, files[i : i + 32], 85091 + i))
    return pd.DataFrame(rows).assign(mode=tag, fit=seed, draws=4)
