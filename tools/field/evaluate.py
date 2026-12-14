"""Locked final weights, frozen meters and matched stochastic trajectories."""

import json
import sys
import torch

from fibwm import timing
from tools.field.fit import folder, jobs, load_fit, SOURCES
from tools.field.probes import probes
from tools.motion.evaluate import parents, forecasts, ttt, diagnostics, rates, physics, DRAWS
from tools.motion.report import curves


@torch.inference_mode()
def measurements(model, ck, source, arm, seed, g, steps, size):
    data, names = forecasts(model, ck, None, {"sources": []}, source, g, steps, size)
    outputs = dict(ttt=ttt(g, data.pop("growth"), names), rates=rates(g, data))
    outputs["physics"], outputs["residual"] = physics(model, None, g)
    outputs["predictions"], outputs["scores"] = diagnostics(data, g, arm, seed)
    return outputs


def evaluate(schedule, source, arm, seed, target):
    path = folder(schedule, source, arm, seed)
    dest = path / "eval" / target
    if (dest / "done.json").is_file():
        return
    work = path / json.loads((path / "ready.json").read_text())["attempt"]
    model, ck = load_fit(work, schedule, source, arm, seed)
    model.eval()
    model.requires_grad_(False)
    g = parents(target == "lj")
    assert not set(g.parent) & {s["seed"] for s in ck["sources"]}
    steps = int(g.forecast_steps.iloc[0])
    assert (g.forecast_steps == steps).all()
    ids = dict(schedule=schedule, source=source, arm=arm, seed=seed, target=target)
    print("EVALUATE", ids, flush=True)
    outputs = measurements(model, ck, source, arm, seed, g, steps, 16)
    if source == target:
        outputs["interventions"], outputs["spectrum"] = probes(model, g)
    outputs["curves"], outputs["shape"] = curves(outputs["ttt"].assign(**ids))
    dest.mkdir(parents=True, exist_ok=True)
    for k, frame in outputs.items():
        frame.assign(**ids).to_csv(dest / (k + ".csv.gz"), index=False)
    info = dict(
        **ids,
        selection="final",
        draws=DRAWS,
        parents=len(g),
        network_unit=ck["time_unit"],
        **timing(16, steps, unit="tau" if target == "lj" else "ps"),
    )
    tmp = dest / "done.tmp"
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(dest / "done.json")
    print("DONE", info, flush=True)


if __name__ == "__main__":
    schedule, index, mode = sys.argv[1:]
    source, arm, seed = jobs(schedule)[int(index)]
    target = source if mode == "direct" else next(k for k in SOURCES if k != source)
    assert mode in ("direct", "transfer")
    evaluate(schedule, source, arm, seed, target)
