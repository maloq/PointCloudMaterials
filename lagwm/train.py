"""Single-device archive training. Example: python -m lagwm.train --archives bank --out run."""
import argparse
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from . import HISTORY, HORIZON, NAME, STEP_PS, VERSION, timing
from .config import LagConfig
from .data import archive_paths, batch_windows, observed_path, read_archive
from .geometry import local_invariants
from .model import LagrangianWorldModel
from .state import lengths, ParticleState
from .partition import (ParticlePrefixPartition, HierarchicalLawSampler, particle_twoview_descriptors,
                        spatial_weights_at)
from .replay import replay_rollout
from .score import archive_multiscale_score, calibrate_model, unbiased_local_psr_loss

SCHEDULE = (1, 4, 16, 32, 64, 128, 256, 512, HORIZON)


def beta_ib(cfg, update, total):
    warm = min(1., update/50)
    progress = max(0., min(1., (update/total-.9)*10))
    return cfg.ib_beta * warm * (cfg.kl_floor + (1-cfg.kl_floor)*.5*(1+math.cos(math.pi*progress)))


@torch.no_grad()
def _index(archives, partition, device, stride):
    """Stream windows, retaining global summaries and a uniform priority reservoir."""
    summaries, rows = [], []
    rng = torch.Generator(device=device).manual_seed(partition.seed)
    keys = torch.empty(0, device=device)
    sites = None
    for p, archive in enumerate(archives):
        n = archive.q.size(1)
        batch = max(1, (8192 if device.type == "cuda" else 512)//n)
        for start in range(0, archive.available, batch*stride):
            offsets = list(range(start, min(start+batch*stride, archive.available), stride))
            data = batch_windows(archives, [(p, i) for i in offsets], 0, device)
            d, g = particle_twoview_descriptors(*data, fast=partition.cfg.fast_kernels)
            summaries.append(g.cpu())
            rows.extend((n, p, i, archive.available) for i in offsets)
            x = d.flatten(0, 1)
            sites = x if sites is None else torch.cat((sites, x))
            keys = torch.cat((keys, torch.rand(len(x), device=device, generator=rng)))
            if len(keys) > 65536:
                keys, ids = keys.topk(65536)
                sites = sites[ids]
    if not rows:
        raise ValueError("No complete windows")
    g = torch.cat(summaries)
    partition.fit(sites.cpu(), g)
    return [(n, c, p, t, avail) for (n, p, t, avail), c in zip(rows, partition.cells(g).tolist())]


def _repeat_state(s):
    return ParticleState(*(None if x is None else torch.cat((x, x)) for x in s))


def objective(model, data, partition, beta, *, graphs=True, cache=None):
    """Only prefix frames enter initialization. All losses share the same two free draws."""
    cfg = model.cfg
    q, v, box, tags = data
    L = lengths(box)
    prefix = q[:, :HISTORY+1], v[:, :HISTORY+1], L[:, :HISTORY+1], tags
    s, kl0, rate0 = model.initialize(*prefix)
    desc, _ = particle_twoview_descriptors(*prefix, fast=model.fast)
    w0 = partition.spatial_weights(desc)
    target = observed_path(q[:, HISTORY:], v[:, HISTORY:], L[:, HISTORY:], s.species_sig)
    t = target.size(1)
    anchors = range(0, t, math.ceil(t/cfg.psr_max_anchors))
    future = sorted({a+k for a in anchors for k in cfg.psr_lags if a+k <= t})
    use_psr = bool(cfg.psr_weight and future)
    result = replay_rollout(model, _repeat_state(s), t, cfg.replay_segment, cfg.use_philox_seeds,
                            cfg.grad_h_clip, seed=random.getrandbits(63), return_psr=use_psr,
                            graphs=graphs, anchors=anchors, observe=[k-1 for k in future], cache=cache)
    es = archive_multiscale_score(result.path, target, s, spatial_w0=w0, model=model)
    psr = es.new_zeros(())
    if use_psr:
        truth = {}
        for k in cfg.psr_lags:
            if k <= t:
                truth[k] = local_invariants(q[:, HISTORY+k]/L[:, HISTORY+k],
                    target[:, k-1, :, 3:6]/s.rms, target[:, k-1, :, :3]/(STEP_PS*s.rms),
                    s.types if cfg.relational_species else None, model.fast, cfg.graph_capacity)
        psr = unbiased_local_psr_loss(dict(zip(anchors, result.psr.unbind(1))),
            dict(zip(future, result.obs.unbind(1))), truth, model.psr_head, anchors, cfg.psr_lags,
            w0, cfg.psr_mmd_weight, cfg.spatial_weight_floor, cfg.spatial_decay_steps)
    times = torch.arange(1, t+1, device=q.device)[:, None]
    weights = spatial_weights_at(w0[:, None], times, cfg.spatial_weight_floor, cfg.spatial_decay_steps)
    rate = (rate0*w0).mean()*cfg.ib_init_weight + (result.rate*weights.repeat(2, 1, 1)).mean()
    loss = es + cfg.psr_weight*psr + beta*rate
    metrics = dict(loss=loss, energy=es, psr=psr, rate=rate,
                   init_bits=kl0.mean()/math.log(2), step_bits=result.kl.mean()/math.log(2))
    return loss, {k: float(x.detach()) for k, x in metrics.items()}


def _publish(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["version"] != VERSION or ck["operator_step_ps"] != STEP_PS or
            ck["history_frames"] != HISTORY+1):
        raise ValueError("Incompatible checkpoint version or clock")
    model = LagrangianWorldModel(LagConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def train_stage(archives, out, *, horizons=SCHEDULE, updates=100, batch=2, lr=3e-4,
                config=LagConfig(), device=None, seed=7, resume=None, graphs=True,
                stride=1, save_every=50, stop_after=None):
    """Train a curriculum. Checkpoint numbers count optimizer updates, starting at one."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    files = list(archive_paths(archives))
    plan = tuple((h, updates) for h in horizons) if isinstance(updates, int) else tuple(
        zip(horizons, updates, strict=True))
    if not plan or min(stride, batch, save_every) < 1 or any(
            h < 1 or h > HORIZON or u < 1 for h, u in plan):
        raise ValueError("Invalid training schedule")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    latest, log = out/"latest.pt", out/"metrics.jsonl"
    if not resume and (log.exists() or latest.exists()):
        raise FileExistsError("Use --resume or choose a fresh output directory")
    experiment = dict(plan=plan, seed=seed, batch=batch, lr=lr, stride=stride, graphs=graphs,
                      files=[str(x.resolve()) for x in files])
    total = sum(u for h, u in plan)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    bank = [read_archive(p) for p in files]
    model = LagrangianWorldModel(config).to(device)
    partition = ParticlePrefixPartition(config, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=lr*.1)
    done = 0
    if resume:
        ck = torch.load(latest if resume is True else resume, map_location="cpu", weights_only=True)
        if ck["experiment"] != experiment or ck["config"] != config.to_dict() or (
                ck["version"], ck["operator_step_ps"]) != (VERSION, STEP_PS):
            raise ValueError("Resume requires an identical experiment and clock")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        partition.load_state_dict(ck["partition"])
        rows, done = ck["rows"], ck["update"]
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        torch.set_rng_state(ck["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        if log.exists():
            lines = log.read_text().splitlines()[:done]
            log.write_text("".join(x+"\n" for x in lines))
    else:
        calibrate_model(model, bank)
        rows = _index(bank, partition, device, stride)
    start = 0
    for stage, (h, count) in enumerate(plan):
        end = start+count
        if done >= end:
            start = end
            continue
        cache = {}
        sampler = HierarchicalLawSampler(rows, h, seed+stage)
        if done > start:
            sampler.load_state_dict(ck["sampler"])
        for u in range(max(start, done)+1, end+1):
            ids = sampler.sample(batch)
            data = batch_windows(bank, ids, h, device)
            beta = beta_ib(config, u, total)
            opt.zero_grad(set_to_none=True)
            loss, metrics = objective(model, data, partition, beta, graphs=graphs, cache=cache)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            metrics.update(update=u, beta_ib=beta, lr=scheduler.get_last_lr()[0], n=data.q.size(2),
                           grad_norm=float(norm), samples=ids, **timing(h))
            opt.step()
            scheduler.step()
            with log.open("a") as stream:
                stream.write(json.dumps(metrics, allow_nan=False)+"\n")
            if u % save_every == 0 or u == end or u == stop_after:
                a, arr, *rest = np.random.get_state()
                checkpoint = dict(name=NAME, version=VERSION, config=config.to_dict(),
                    experiment=experiment, update=u, model=model.state_dict(), optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(), sampler=sampler.state_dict(), rows=rows,
                    partition=partition.state_dict(), python_rng=random.getstate(),
                    numpy_rng=(a, arr.tolist(), *rest), rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    **timing(h))
                _publish(checkpoint, out/f"step_{u:03d}.pt")
                _publish(checkpoint, latest)
            if u == stop_after:
                return model
        start = end
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizons", nargs="+", type=int, default=SCHEDULE)
    parser.add_argument("--updates", type=int, nargs="+", default=[100])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume", nargs="?", const=True)
    parser.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    args.config = LagConfig.from_dict(json.loads(args.config.read_text())) if args.config else LagConfig()
    if len(args.updates) == 1:
        args.updates = args.updates[0]
    train_stage(**vars(args))


if __name__ == "__main__":
    main()
