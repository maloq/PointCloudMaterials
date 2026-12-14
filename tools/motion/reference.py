"""Evaluate preserved 520-update pilots on the identical, held-out 80-step windows."""

import json
from pathlib import Path
import torch
from fibwm.train import restore, training_panels
from tools.motion.modes import inputs, ROOT, SOURCES_LIST
from tools.motion.validation import Monitor


@torch.inference_mode()
def run():
    dest = ROOT / "reference"
    dest.mkdir(exist_ok=True, parents=True)
    for source in SOURCES_LIST:
        pilots = sorted((ROOT / "fits").glob(f"{source}-*/ready.json"))
        if not pilots:
            continue
        paths, loader = inputs(source)
        specs, groups = training_panels(paths, "cuda", loader)
        monitor = Monitor(None, source)
        monitor.prepare(groups, {"sources": specs})
        for p in pilots:
            path = dest / (p.parent.name + ".csv")
            if path.exists():
                continue
            r = json.loads(p.read_text())
            model, ck = restore(
                p.parent / r["attempt"] / "local/weights.pt",
                "cuda",
                unit="tau" if source == "lj" else "ps",
            )
            assert (
                ck["updates"] == 520 and ck["trained_steps"] == 80 and not any(ck["beta"].values())
            )
            assert ck["sources"] == specs and model.operator.allocation is None
            monitor.path = path.with_suffix(".tmp")
            assert not monitor.path.exists()
            print(p.parent.name, flush=True)
            monitor.record(model, 520, 0, 520, 520, 80)
            monitor.path.replace(path)
        del monitor, groups
    print("END", flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.16)
    run()
