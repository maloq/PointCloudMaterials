"""Short training and restore test on both the capped and unrestricted field."""

from pathlib import Path
import tempfile
import torch

from fibwm.train import train, restore
from tools.motion.modes import inputs
from tools.field.fit import configuration
from tools.motion.validation import Monitor
from tools.field.probes import probes
from tools.motion.evaluate import parents, physics, forecasts, ttt, rates
from tools.motion.report import curves


def stress(source, arm, batch):
    paths, loader = inputs(source)
    cfg, beta = configuration(arm)
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(dir="field") as d:
        path = Path(d)
        print("TEST", source, arm, batch, flush=True)
        train(
            paths,
            path / "local",
            cfg=cfg,
            beta=beta,
            loader=loader,
            plan=((16, 4), (80, 4)),
            batch=batch,
            correlation_weight=0.3,
            log_every=1,
            monitor=Monitor(path / "train.csv", source),
        )
        model, ck = restore(
            path / "local/weights.pt", "cuda", unit="tau" if source == "lj" else "ps"
        )
        assert ck["updates"] == 8 and model.cfg == cfg
        model.eval().requires_grad_(False)
        if arm != "ib16":
            group = parents(source == "lj")
            changes, eig = probes(model, group)
            print("PROBES", len(changes), len(eig), flush=True)
            with torch.inference_mode():
                physics(model, None, group, smoke=True)
                for g in (group, parents(source != "lj")):
                    sample = g.iloc[:4]
                    data, names = forecasts(
                        model,
                        ck,
                        None,
                        {"sources": []},
                        source,
                        sample,
                        int(sample.forecast_steps.iloc[0]),
                        4,
                    )
                    table = ttt(sample, data.pop("growth"), names)
                    assert not rates(sample, data).empty
                    _, shape = curves(
                        table.assign(
                            schedule="test",
                            arm=arm,
                            seed=42,
                            source=source,
                            target=sample.material.iloc[0],
                        )
                    )
                    assert len(shape) == 5 * len(names)
        print("PASS", source, arm, torch.cuda.max_memory_reserved() / 2**30, flush=True)


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for source, arm, batch in [("metals", "unified", 6), ("lj", "trace", 6), ("lj", "ib16", 6)]:
        stress(source, arm, batch)
        torch.cuda.empty_cache()
