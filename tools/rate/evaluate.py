"""Evaluate the free path before joining atomic event times. All inputs are prefixes."""

import json
from pathlib import Path
import sys
import numpy as np
import torch
from fibwm import timing, STEP_PS
from fibwm.budget import HARD
from fibwm.collective import restore_collective
from fibwm.correlation import LAGS, correlations
from fibwm.data import check_clock, load
from fibwm.geometry import geometry
from fibwm.simulate import simulate, validate_test
from fibwm.train import restore
from tools.rate.train import paths, folder
from tools.spatial.replay import output, SEED
from tools.spatial.trace import windows, observed
from tools.spatial.retention import OBS
from ttt.meter import restore_meter
from ttt.evaluate import crossings, THRESHOLDS

DATA = Path("rate_data")
IN_DOMAIN = ("dev", "blind")


class Observer:
    """Aggregate after sampling, without changing simulation or RNG."""

    def __init__(self, model, draws):
        self.model = model
        self.draws = draws
        self.maps = []
        self.bank = []
        self.decode = model.decode

    def initialize(self, *args, **kwargs):
        s, r, c = self.model.initialize(*args, **kwargs)
        self.record(s, r)
        return s, r, c

    def step(self, *args, **kwargs):
        s, r = self.model.step(*args, **kwargs)
        self.record(s, r)
        return s, r

    def record(self, s, r):
        v = torch.stack(r, -1).unflatten(0, (-1, self.draws)).mean(1)
        self.maps.append(v)
        if hasattr(s, "bank"):
            self.bank.append(s.bank.view(-1, self.draws))


def read_batch(entries, ck, sc):
    x, attrs, ticks = [], [], []
    for p in entries:
        fields, a, t = load(p)
        validate_test(a, ck)
        assert not any(b["seed"] == a["seed"] for b in sc["sources"])
        assert len(t[0]) == 17 and fields.shape[1] == 16 and int(p.parent.name) == a["seed"]
        check_clock(t, a["md_step_ps"])
        x.append(fields[0])
        attrs.append(a)
        ticks.append(t[0])
    return torch.as_tensor(np.stack(x), device="cuda").float(), attrs, ticks


def read_truth(p, a, t, group, n):
    with np.load(p.with_name("truth.npz")) as r:
        assert r["group"] == group and all(
            r[k] == a[k] for k in ("seed", "source", "md_step_ps", "n_atoms")
        )
        assert all(r[k] == v for k, v in timing(16, n).items())
        assert tuple(r["lags"]) == LAGS and len(r["ticks"]) == n + 17
        check_clock(r["ticks"], a["md_step_ps"])
        np.testing.assert_array_equal(r["ticks"][:17], t)
        return (
            r["future"],
            r["counts"],
            r["ticks"],
            str(r["material"]),
            int(r["T_K"]),
            float(r["density"]),
        )


def geo_of(attrs):
    pitch = torch.tensor([a["pitch_r0"] for a in attrs], device="cuda")
    return pitch, geometry(attrs[0]["side"], pitch, 3.6, 2.8, 0.75)


def readouts(x, n, geo, meters):
    return [meters[0](x, n), meters[1](x, n, geo)]


def limits(group, tag, seed):
    if group == "large":
        return 800, 2, 1, 8
    if group == "transfer":
        return 984, 4, 12, 16
    return None, 8, 16, 16


def rate_check(cfg, bits, credit):
    if not torch.isfinite(bits).all() or bits.min() < -1.0e-5:
        raise FloatingPointError("Invalid KL")
    if cfg.allocation not in HARD:
        return
    spent = bits.sum(-1)
    if cfg.allocation == "time":
        if (
            not torch.isfinite(credit).all()
            or credit.min() < 0
            or credit.max() > 8 * cfg.bits + 1.0e-5
        ):
            raise FloatingPointError("Bank out of range")
        spent = spent + credit[..., 1:] - credit[..., :-1]
    if (spent > cfg.bits + max(0.001, cfg.bits * 0.00005)).any():
        raise ValueError(f"Budget overspend {spent.max()} > {cfg.bits}")


def forecast(model, slow, meters, x, attrs, n, draws, chunk, rng):
    # No target, event, temperature or material is passed to the simulator.
    pitch, geo = geo_of(attrs)
    b = len(x)
    n_atoms = attrs[0]["n_atoms"]
    tap = Observer(model, draws)
    flows, sites, rates = [], [], []
    selected = []
    k = 0
    global_bits = {}
    for y, initial, env, r in simulate(
        tap,
        x,
        pitch,
        n,
        draws=draws,
        chunk=chunk,
        collective=slow,
        collective_rates=global_bits,
        collective_seed=rng,
    ):
        phase = readouts(y, n_atoms, geo, meters)
        flows.append(torch.stack([v.sum(-2) for v in phase], -2) / n_atoms)
        maps = [y[..., 1, OBS].norm(dim=-1)] + [v[..., 2] for v in phase]
        sites.append(torch.stack(maps, -2).mean(1))
        rates.append(r)
        for lag in LAGS:
            if k < lag <= k + y.shape[2]:
                selected.append(y[:, :, lag - k - 1].clone())
        k += y.shape[2]
    assert k == n and len(tap.maps) == n + 1
    bits = torch.cat(rates, 2)
    bank = torch.stack(tap.bank, -1) if tap.bank else bits.new_zeros(b, draws, n + 1)
    rate_check(model.cfg, bits, bank)
    flow = torch.cat(flows, 2)
    site = torch.cat(sites, 1)
    local = torch.stack(tap.maps, 1)
    if not all(torch.isfinite(v).all() for v in (flow, site, local)):
        raise FloatingPointError("Nonfinite rollout")
    g = geometry(attrs[0]["side"], pitch.repeat_interleave(draws), 3.6, 2.8, 0.75)
    c = correlations(
        x[:, -1].repeat_interleave(draws, 0), torch.stack(selected, 2).flatten(0, 1), g
    )
    return dict(
        flow=flow,
        site=site,
        local=local,
        op=bits,
        bank=bank,
        initial=initial,
        env=env,
        correlation=c.view(b, draws, *c.shape[1:]),
        **global_bits,
    )


def event(a, ticks):
    with np.load(Path("spatial/growing/md") / f"{a['seed']}.npz") as r:
        assert r["source"] == a["source"] and a["seed"] == r["seed"]
        np.testing.assert_array_equal(r["ticks"], ticks)
        k = int(r["event30"])
        if k <= 0:
            return k, -1, np.zeros(a["side"] ** 3)
        mass = r["map30"].astype(float)
        return k, int(r[f"prior_shared_{k}"]), mass / mass.sum()


def summarize_batch(
    directory, group, entries, attrs, times, x, pred, meters, n, draws, tag, seed, rng
):
    targets = [read_truth(p, a, t, group, n) for p, a, t in zip(entries, attrs, times)]
    _, geo = geo_of(attrs)
    future = torch.as_tensor(np.stack([v[0] for v in targets]), device=x.device).float()
    md_corr = correlations(x[:, -1], future, geo).cpu().numpy()
    historical = x[..., 1, OBS].mean(1).norm(dim=-1)
    n_atoms = attrs[0]["n_atoms"]
    history_phase = readouts(x, n_atoms, geo, meters)
    md_phase = readouts(future, n_atoms, geo, meters)
    frozen = torch.stack([historical] + [p[..., 2].mean(1) for p in history_phase], 1)
    measured = torch.stack([p.sum(-2) / n_atoms for p in md_phase], 2)
    for i, (a, truth) in enumerate(zip(attrs, targets)):
        future, counts, ticks, mat, temp, rho = truth
        k, shared, mass = (
            event(a, ticks) if group in IN_DOMAIN else (-1, -1, np.zeros(a["side"] ** 3))
        )
        indices = np.array([0, *LAGS, *[max(0, k - t) for t in (80, 16, 1, 0)]])
        site = pred["site"][i, k - 1] if k > 0 else torch.zeros_like(frozen[i])
        per_step = pred["op"][i]
        rates = pred["local"][i]
        actual = per_step.mean(0)
        torch.testing.assert_close(actual, rates[1:].mean(-2), atol=2.0e-5, rtol=1.0e-5)
        frac = pred["flow"][i].cpu().numpy()
        ref = counts[:, 0] / n_atoms
        times_md = np.array([crossings(ref, q) for q in THRESHOLDS])
        times_pred = np.stack([crossings(frac[..., 1].transpose(2, 0, 1), q) for q in THRESHOLDS])
        # Only the MD time selects the evaluation frame; the whole simulation is already complete.
        arrays = {
            key: pred[key][i].cpu().numpy()
            for key in (
                "initial",
                "env",
                "global_state_bits",
                "global_env_bits",
                "bank",
                "correlation",
            )
        }
        output(
            directory / f"{a['seed']}.npz",
            **timing(16, n),
            **arrays,
            tag=tag,
            fit=seed,
            draws=draws,
            local_seed=SEED,
            slow_seed=rng,
            source=a["source"],
            parent=a["seed"],
            n_atoms=n_atoms,
            side=a["side"],
            material=mat,
            T_K=temp,
            density=rho,
            group=group,
            ticks=ticks,
            step_md_ps=a["md_step_ps"],
            time_ps=STEP_PS * np.arange(1, n + 1),
            lags=LAGS,
            lag_ps=np.array(LAGS) * STEP_PS,
            md_correlation=md_corr[i],
            op=actual.cpu().numpy(),
            budget_indices=indices,
            rate_maps=rates[indices.tolist()].cpu().numpy(),
            op_peak_share=(
                rates[1:].sum(-1).topk(round(a["side"] ** 3 * 0.1), dim=-1).values.sum(-1)
                / rates[1:].sum((-1, -2)).clamp_min(1.0e-8)
            )
            .cpu()
            .numpy(),
            mass=mass,
            site=site.cpu().numpy(),
            history=frozen[i].cpu().numpy(),
            onset=k,
            shared=shared,
            site_columns=["order", "joint", "spatial"],
            md_meter=measured[i].cpu().numpy(),
            counts=counts,
            levels=THRESHOLDS,
            t_md=times_md,
            t_pred=times_pred,
            flow=frac.mean(0),
            meters=["joint", "spatial"],
        )


def short_sites(root, model, ck, sc, slow, meters, tag, seed):
    for lead in (16, 80):
        rng, cases, horizon, stop, bs, chunk = next(windows(str(lead), ck))
        assert stop == lead and len(cases) == (39 if lead == 16 else 37)
        torch.manual_seed(rng)
        directory = root / f"near{lead}"
        for j in range(0, len(cases), bs):
            batch = cases[j : j + bs]
            x = torch.as_tensor(np.stack([v for v, a, t in batch]), device="cuda").float()
            attrs = [a for v, a, t in batch]
            for a in attrs:
                assert a["seed"] not in {s["seed"] for s in ck["sources"] + sc["sources"]}
                a.update(n_atoms=2048, side=8)
            pitch, geo = geo_of(attrs)
            hist = torch.stack(
                [x[..., 1, OBS].mean(1).norm(dim=-1)]
                + [v[..., 2].mean(1) for v in readouts(x, 2048, geo, meters)],
                1,
            )
            truth = observed(batch)
            tap = Observer(model, 8)
            k = 0
            bits = []
            for y, initial, env, r in simulate(
                tap,
                x,
                pitch,
                horizon,
                draws=8,
                chunk=chunk,
                collective=slow,
                collective_seed=(rng ^ 0x5854) + j,
            ):
                bits.append(r)
                if k < lead <= k + y.shape[2]:
                    at = y[:, :, lead - k - 1]
                    site = torch.stack(
                        [at[..., 1, OBS].norm(dim=-1)]
                        + [v[..., 2] for v in readouts(at, 2048, geo, meters)],
                        2,
                    ).mean(1)
                k += y.shape[2]
            op = torch.cat(bits, 2)
            bank = torch.stack(tap.bank, -1) if tap.bank else op.new_zeros(len(x), 8, k + 1)
            rate_check(model.cfg, op, bank)
            assert k == horizon and torch.isfinite(site).all()
            for i, (_, a, t) in enumerate(batch):
                output(
                    directory / f"{a['seed']}.npz",
                    **timing(16, lead),
                    history_ticks=t,
                    parent=a["seed"],
                    fit=seed,
                    draws=8,
                    tag=tag,
                    source=a["source"],
                    local_seed=rng,
                    site=site[i].cpu().numpy(),
                    history=hist[i].cpu().numpy(),
                    mass=truth[i].cpu().numpy(),
                    rate_maps=torch.stack([tap.maps[u][i] for u in (0, 1, lead)]).cpu().numpy(),
                    budget_indices=[0, 1, lead],
                    op=op[i, :, :lead].mean(0).cpu().numpy(),
                    bank=bank[i, :, : lead + 1].cpu().numpy(),
                )
        print("near", lead, len(cases), flush=True)


def entries(group):
    batches = {}
    for path in sorted((DATA / group).glob("*/fields.npz")):
        with np.load(path) as a:
            key = (int(a["n_atoms"]), int(a["side"]))
            name = str(a["source"])
        with np.load(path.with_name("truth.npz")) as r:
            mat = str(r["material"])
            n = int(r["forecast_steps"])
        batches.setdefault((mat, n, *key), []).append((name, path))
    expected = dict(dev=34, blind=24, transfer=80, large=9)
    assert sum(map(len, batches.values())) == expected[group]
    for key, pairs in sorted(batches.items()):
        yield key, [p for name, p in sorted(pairs)]


@torch.inference_mode()
def run(tag, seed, external=False):
    root = folder(tag, seed)
    assert (root / "ready.json").is_file()
    loc, weights = paths(tag, seed)
    model, ck = restore(loc, "cuda")
    slow, sc = restore_collective(weights, "cuda", loc)
    meters = [
        restore_meter(path, ck["sources"], "cuda")
        for path in ("study/meter-joint.pt", "rate/spatial.pt")
    ]
    assert ck["seed"] == seed == sc["seed"]
    groups = (external,) if external else IN_DOMAIN
    if external and external not in ("transfer", "large"):
        raise ValueError(external)
    parents = set()
    for group in groups:
        directory = root / group
        expected, draws, bs, chunk = limits(group, tag, seed)
        for (mat, n, count, side), files in entries(group):
            assert n == (expected or (1984 if mat == "Ni" else 984))
            torch.manual_seed(SEED)
            for j in range(0, len(files), bs):
                batch = files[j : j + bs]
                x, attrs, times = read_batch(batch, ck, sc)
                for a in attrs:
                    assert a["seed"] not in parents
                    parents.add(a["seed"])
                rng = (SEED ^ 0x5854) + j
                pred = forecast(model, slow, meters, x, attrs, n, draws, chunk, rng)
                summarize_batch(
                    directory, group, batch, attrs, times, x, pred, meters, n, draws, tag, seed, rng
                )
                del pred
                print(tag, seed, group, mat, side, j + len(batch), len(files), flush=True)
    if not external:
        short_sites(root, model, ck, sc, slow, meters, tag, seed)
    dest = root / (f"{external}.json" if external else "done.json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                tag=tag,
                fit=seed,
                parents=sorted(parents),
                groups=groups,
                step_ps=STEP_PS,
                history_fields=16,
                history_ps=1.6,
            )
        )
    )
    tmp.replace(dest)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.38)
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else False)
