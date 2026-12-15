"""Paired first-epoch replays. Preserve the old minibatch and LR schedule."""
import json
from pathlib import Path
import sys
import time
import torch

from fibwm.model import Config
from fibwm.train import Beta, restore, train
from tools.motion.fit import BATCH, EPOCHS
from tools.motion.modes import inputs

P = Path("liquid")
ARMS = {
    "base": {}, "cap": dict(cap_only=True), "white": dict(cap_only=True, innovation=True),
}


def config(*, allocation="channel", **kwargs):
    kwargs.setdefault("reference", "persistence")
    kwargs.setdefault("bits", None if allocation == "none" else 64.0)
    return Config(unified=True, memory=False, allocation=allocation, **kwargs)


def pilot(tag, cfg, seed):
    dest = P / "pilots" / tag
    done = dest / "ready.json"
    if done.exists():
        return
    work = dest / f"fit-{time.time_ns()}"
    paths, loader = inputs("metals")
    assert len(paths)==18
    print(tag, "FIT", cfg, flush=True)
    model = train(paths, work, cfg=cfg, beta=Beta(operator=0), seed=seed, loader=loader,
                  epoch_steps=EPOCHS, batch=BATCH, mixed=True, cosine_lr=True,
                  correlation_weight=.3, log_every=10, stop_epoch=1, replay_updates=(1902,))
    assert all(torch.isfinite(t).all() for t in model.parameters())
    del model
    model, ck = restore(work/"weights.pt")
    assert ck["step_ps"]==.1 and ck["updates"]==2188 and ck["trained_steps"]==80
    assert model.cfg==cfg and (work/"before-1902.pt").exists()
    log = [json.loads(l) for l in (work/"metrics.jsonl").read_text().splitlines()]
    stats = dict(tag=tag, seed=seed, peak=max(r["grad"] for r in log),
                 over1000=sum(r["grad"]>1e3 for r in log), updates=ck["updates"],
                 checkpoint=str(work/"weights.pt"), graph_steps=ck["graph_steps"],
                 loss=log[-1]["loss"], seconds=log[-1]["elapsed"],
                 step_ps=.1, history_fields=16, history_ps=1.6, forecast_steps=80, forecast_ps=8.)
    dest.mkdir(exist_ok=True,parents=True)
    tmp=done.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats,indent=2,allow_nan=False))
    tmp.replace(done)
    print("READY",stats,flush=True)


if __name__=="__main__":
    arm, seed = sys.argv[1:]
    torch.cuda.set_per_process_memory_fraction(.35)
    pilot(arm+"-"+seed,config(**ARMS[arm]),int(seed))
