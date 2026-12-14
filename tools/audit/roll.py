"""Free liquid_v3 trajectories with no reader feedback. Run on GPU per shard."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from fibwm import data, timing
from fibwm.budget import NATS
from fibwm.train import restore
from tools.growth import readout
from tools.liquid import meter
from tools.liquid import v3_suite as v3

from .panel import panel


def prices(op, z, env, geo):
    """Actual operator KL by scalar/l1-3/l4/l6/motion vs learned and common OU."""
    a = op.allocation
    if op.cfg.innovation or op.cfg.thermal or op.cfg.allocation != "channel":
        raise ValueError("Unsupported transition")
    center, ls = op.reference(z, env, geo)
    mu, log, features = op.parameters_at(z, env, geo)
    u = geo.whiten(mu - center) * (-ls).exp()
    h = 2**0.5 * ((log - ls) @ a.blocks / a.size)
    shift, ratio = a.limit(u, h, a.grants(features, None)[0])
    diff = ls - op.log_reference_std
    offset = geo.whiten(center - op.keep * z) * (-op.log_reference_std).exp()
    groups = []
    for delta, l in (
        (shift, ratio @ a.blocks.T),
        (offset + shift * diff.exp(), diff + ratio @ a.blocks.T),
    ):
        costs = (delta.square() + torch.expm1(2 * l) - 2 * l) / NATS
        s, q, r = costs.split((8, 40, 40), -1)
        groups.extend(t.sum(-1) for t in (s, *(q + r).split((15, 9, 13, 3), -1)))
    return torch.stack(groups, -1)


def slice_geo(g, sel):
    return type(g)(g.side, *(x[sel] for x in g[1:]))


def flat_state(state):
    return (state.z, state.env, *state.geometry[1:])


class Replay:
    """Replay fixed-size CUDA blocks with live inputs and fresh PyTorch RNG."""

    def __init__(self, model, block=4):
        self.model = model
        self.n = block
        self.graph = None

    def steps(self, s):
        z, r = [], []
        for _ in range(self.n):
            s, rate = self.model.step(s)
            z.append(s.z)
            r.append(rate.total)
        return torch.stack(z, 1), torch.stack(r, 1)

    def __call__(self, state):
        if not state.z.is_cuda or self.n == 1:
            return self.steps(state)
        if self.graph is None:
            self.static = type(state)(
                state.z.clone(), state.env.clone(), slice_geo(state.geometry, slice(None))
            )
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.steps(self.static)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.steps(self.static)
        for t, v in zip(flat_state(self.static), flat_state(state)):
            if t.data_ptr() != v.data_ptr():
                t.copy_(v)
        self.graph.replay()
        return [v.clone() for v in self.out]


def measure(hist, obs, geo, growth, graph):
    x = torch.cat((hist, obs), 1)
    summary = growth(readout.descriptors(x, geo))
    nodes = graph.observe(x, geo)[1]
    return x[:, -4:].clone(), summary, nodes


def components(nodes):
    return meter.components(nodes.reshape(-1, 512, 16), meter.neighbors()).reshape(
        *nodes.shape[:2], 5
    )


def atomic(path, **values):
    temp = path.with_suffix(".pending")
    with temp.open("wb") as stream:
        np.savez(stream, **values)
    temp.replace(path)


def readers(rows, device):
    ids = {r["parent"] for r in rows}
    refs = torch.load("growth/structural.pt", weights_only=True, map_location="cpu")["sources"]
    edges = torch.load("liquid/connectivity.pt", weights_only=True, map_location="cpu")["parents"]
    if ids.intersection(refs + edges):
        raise ValueError("Reader overlap")
    return readout.restore(device, [{"seed": s} for s in refs]), meter.restore(device)


def load_cases(group, device):
    xs, pitches = [], []
    for r in group:
        path = v3.field(r)
        with np.load(path) as a:
            if (
                a["seed"] != r["parent"]
                or a["split"] != "test"
                or a["side"] != 8
                or a["n_atoms"] != 2048
            ):
                raise ValueError(path)
            if any(a[k] != v for k, v in timing(16, 960).items()):
                raise ValueError("Clock mismatch")
            data.check_clock(a["md_steps"], a["md_step_ps"])
            if not np.array_equal(a["indices"].ravel(), np.arange(976)):
                raise ValueError("Nonconsecutive")
            xs.append(a["fields"][:16].astype(np.float32))
            pitches.append(a["pitch_r0"].item())
    return torch.tensor(np.stack(xs), device=device), torch.tensor(pitches, device=device)


def details(rows):
    chosen = {}
    for r in rows:
        k = (r["material"], r["T"], r.get("cooling_ps", 20))
        chosen.setdefault(k, r["parent"])
    return set(chosen.values())


def ordered(rows):
    # Round-robin across material, temperature and cooling. No conditioning on outcomes.
    def key(r):
        return r["material"], r["T"], r.get("cooling_ps", 20)

    bins = {}
    for r in rows:
        bins.setdefault(key(r), []).append(r)
    keys = sorted(bins, key=lambda k: hashlib.sha256(str(k).encode()).hexdigest())
    return [
        bins[k][i] for i in range(max(map(len, bins.values()))) for k in keys if i < len(bins[k])
    ]


@torch.inference_mode()
def simulate(model, replay, growth, graph, x, pitches, steps, draws, key, detail):
    torch.manual_seed(key)
    hist = x.repeat_interleave(draws, 0)
    state, s0, e0 = model.initialize(hist, pitches.repeat_interleave(draws))
    geo = state.geometry
    recon = model.decode_latent(state.z, geo, noise=False) * model.scale + model.center
    past = hist[:, -4:].clone()
    outputs, links, rates, raw, kl = [], [], [], [], []
    sel = torch.as_tensor(detail, device=x.device) * draws if detail else None
    for i in range(0, steps, 16):
        zs, rr = [], []
        first = state.z
        for _ in range(16 // replay.n):
            z, rate = replay(state)
            state = state._replace(z=z[:, -1])
            zs.append(z)
            rr.append(rate)
        z = torch.cat(zs, 1)
        cost = torch.cat(rr, 1)
        # Separate observation noise from the transition stream.
        with torch.random.fork_rng(devices=[z.device] if z.is_cuda else []):
            torch.manual_seed(key + 100000 + i)
            obs = model.decode_latent(z, geo) * model.scale + model.center
        past, counts, nodes = measure(past, obs, geo, growth, graph)
        outputs.append(counts)
        links.append(nodes)
        rates.append(cost.mean(2))
        if detail:
            raw.append(obs[sel].half())
            prev = torch.cat((first[sel, None], z[sel, :-1]), 1)
            idx = sel.repeat_interleave(16)
            byblock = prices(
                model.operator, prev.flatten(0, 1), state.env[idx], slice_geo(geo, idx)
            )
            kl.append(byblock.unflatten(0, (len(detail), 16)))
    counts = torch.cat(outputs, 1)
    nodes = torch.cat(links, 1)
    rates = torch.cat(rates, 1)
    if (
        not all(torch.isfinite(q).all() for q in (counts, rates, nodes))
        or rates.max() > model.cfg.bits + 0.003
    ):
        raise ValueError("Bad simulation")
    comps = components(nodes.cpu().numpy())
    result = {
        "counts": counts.cpu().numpy(),
        "graph": comps,
        "bits": rates.cpu().numpy(),
        "state_bits": s0.total.mean(-1).cpu().numpy(),
        "env_bits": e0.cpu().numpy(),
    }
    extra = {}
    if detail:
        byblock = torch.cat(kl, 1)
        torch.testing.assert_close(
            byblock[..., :5].sum(-1).mean(-1), rates[sel], atol=0.003, rtol=0.0002
        )
        for k, t in enumerate(detail):
            j = t * draws
            extra[t] = {
                "obs": torch.cat([v[k] for v in raw], 0).cpu().numpy(),
                "prices": byblock[k].half().cpu().numpy(),
                "recon": recon[j].cpu().numpy(),
                "node": nodes[j, :, :, :3].half().cpu().numpy(),
            }
    return result, extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--steps", type=int, default=960)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--group", choices=("all", "normal", "fast", "local", "extra"), default="all"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--block", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if args.steps % 16 or not 0 < args.steps <= 960 or args.draws <= 0:
        raise ValueError(args)
    device = "cuda"
    ckpt = (
        Path("liquid/long") / args.tag / (f"stage-{args.stage}.pt" if args.stage else "weights.pt")
    )
    tag = args.tag + (f"-s{args.stage}" if args.stage else "")
    if args.steps != 960 or args.draws != 16:
        tag += f"-{args.steps}x{args.draws}"
    dest = Path("results") / tag
    dest.mkdir(exist_ok=True, parents=True)
    model, ck = restore(ckpt, device)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    rows = panel()
    if {r["parent"] for r in rows} & {s["seed"] for s in ck["sources"]}:
        raise ValueError("Training overlap")
    if ck["history_fields"] != 16 or ck["step_ps"] != 0.1:
        raise ValueError(ckpt)
    growth, graph = readers(rows, device)
    replay = Replay(model, args.block)
    full = details(rows)
    queue = ordered(panel(args.group))[args.shard :: args.shards]
    pending = []
    for r in queue:
        file = dest / f"{r['parent']}.npz"
        if not file.exists():
            pending.append(r)
        else:
            with np.load(file) as a:
                if str(a["sha"]) != sha:
                    raise ValueError("Checkpoint changed")
    if not args.follow:
        pending = [r for r in pending if v3.field(r).exists()]
    if args.limit:
        pending = pending[: args.limit]
    print(
        tag,
        len(pending),
        "test melts",
        ck["trained_steps"],
        "trained steps",
        len(ck["sources"]),
        "train parents",
        sha,
    )
    if not pending and not queue:
        raise RuntimeError("No inputs")
    start = time.monotonic()
    i = 0
    count = len(pending)
    while pending:
        group = [r for r in pending if v3.field(r).exists()][: args.batch]
        if len(group) < min(args.batch, len(pending)):
            if time.monotonic() - start > 4900:
                raise TimeoutError("Waiting for fields")
            time.sleep(8)
            continue
        pending = [r for r in pending if r not in group]
        batch = group + [group[-1]] * (args.batch - len(group))
        dh = [j for j, r in enumerate(group) if r["parent"] in full]
        x, pitch = load_cases(batch, device)
        key = 72123 + batch[0]["parent"]
        result, extra = simulate(
            model, replay, growth, graph, x, pitch, args.steps, args.draws, key, dh
        )
        for j, r in enumerate(group):
            sel = slice(j * args.draws, (j + 1) * args.draws)
            meta = dict(
                parent=r["parent"],
                material=r["material"],
                T=r["T"],
                cool=r.get("cooling_ps", 20),
                tag=tag,
                sha=sha,
                trained_steps=ck["trained_steps"],
                seed=key,
                slot=j,
                **timing(16, args.steps),
            )
            if j in extra:
                atomic(dest / f"field-{r['parent']}.npz", **meta, **extra[j])
            atomic(dest / f"{r['parent']}.npz", **meta, **{k: v[sel] for k, v in result.items()})
        i += len(group)
        print(
            i,
            "/",
            count,
            round(time.monotonic() - start, 2),
            "s",
            torch.cuda.max_memory_allocated() // 2**20,
            "MiB",
        )


if __name__ == "__main__":
    main()
