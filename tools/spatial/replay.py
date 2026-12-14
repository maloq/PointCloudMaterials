"""Spatial predictions with precisely the same histories, RNG and weights as TTT."""

from pathlib import Path
import sys
import numpy as np
import torch
from fibwm import timing, STEP_PS
from fibwm.train import restore
from fibwm.collective import restore_collective
from fibwm.simulate import simulate
from tools.kinetics.simulate import histories
from ttt.meter import restore_meter
from ttt.evaluate import crossings
from fibwm.data import check_clock

ROOT = Path("spatial")
DRAWS = 8
SEED = 2681


def load_fit(fit):
    folder = "dense" if fit == 42 else f"dense-{fit}"
    weights = Path("kinetics") / folder / "weights.pt"
    base = Path("slow") / f"coupled-{fit}"
    model, ck = restore(weights, "cuda")
    slow, sc = restore_collective(base / "weights.pt", "cuda", weights)
    meter = restore_meter("study/meter-joint.pt", ck["sources"], "cuda")
    assert ck["history_fields"] == sc["history_fields"] == 16 and ck["seed"] == sc["seed"] == fit
    return model, ck, slow, sc, meter, base / ("local-" + folder) / "holds"


def prefix_scores(meter, x):
    v = meter(x, 2048)
    return dict(
        last=v[:, -1, :, 2],
        history=v[..., 2].mean(1),
        bulk_history=v[..., 1].mean(1),
        orient=x[..., 1, 28:41].mean(1).norm(dim=-1),
        power=x[..., 1, 28:41].norm(dim=-1).mean(1),
    )


def output(target, **fields):
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **fields)
    target.with_suffix(".tmp").replace(target)


@torch.inference_mode()
def free(fit, mat):
    model, ck, slow, sc, meter, holds = load_fit(fit)
    for group in ("blind", "dev"):
        cases = histories(mat, ck, group)
        with np.load(holds / group / (mat + ".npz")) as prior:
            actual = prior["generated"]
            np.testing.assert_array_equal(prior["parents"], [a["seed"] for _, a, _ in cases])
            np.testing.assert_array_equal(prior["history_ticks"], [t for _, _, t in cases])
            assert prior["draws"] == DRAWS and prior["draw_seed"] == SEED
            n = actual.shape[2]
            assert all(prior[k] == v for k, v in timing(16, n).items())
        torch.manual_seed(SEED)
        for start in range(0, len(cases), 128 // DRAWS):
            chunk = cases[start : start + 128 // DRAWS]
            x = torch.tensor(np.stack([v for v, a, t in chunk]), device="cuda").float()
            pitch = torch.tensor([a["pitch_r0"] for v, a, t in chunk], device="cuda")
            assert not ({a["seed"] for v, a, t in chunk} & {s["seed"] for s in sc["sources"]})
            local = []
            for y, _, _, _ in simulate(
                model,
                x,
                pitch,
                n,
                draws=DRAWS,
                chunk=32,
                collective=slow,
                collective_seed=(SEED ^ 0x5854) + start,
            ):
                local.append(meter(y, 2048)[..., 1:3].contiguous())
            maps = torch.cat(local, dim=2)
            assert torch.isfinite(maps).all()
            mean = maps.mean(1).cpu().numpy()
            summary = maps.sum(-2).cpu().numpy()
            np.testing.assert_allclose(
                summary[..., 0] / 2048, actual[start : start + len(chunk)], rtol=2.0e-5, atol=2.0e-6
            )
            # Locate each generated event without any reference to the MD clock.
            times = crossings(summary[..., 1] / 2048, 30 / 2048)
            starts = np.rint(np.nan_to_num(times) / STEP_PS).astype(int)
            initial = {k: v.cpu().numpy() for k, v in prefix_scores(meter, x).items()}
            for i, (_, a, t) in enumerate(chunk):
                at = np.zeros((DRAWS, 512), dtype=np.float32)
                for j, k in enumerate(starts[i]):
                    if k:
                        at[j] = maps[i, j, k - 1, :, 1].cpu().numpy()
                output(
                    ROOT / "free" / str(fit) / f"{a['seed']}.npz",
                    **timing(16, n),
                    seed=a["seed"],
                    fit=fit,
                    material=mat,
                    group=group,
                    source=a["source"],
                    history_ticks=t,
                    draw_seed=SEED,
                    draws=DRAWS,
                    fields=mean[i],
                    starts=starts[i],
                    own=at,
                    **{k: v[i] for k, v in initial.items()},
                )
            del maps, local
            print("verified", fit, mat, group, start, len(chunk), flush=True)


@torch.inference_mode()
def near(fit, lead, growing=False):
    model, ck, slow, sc, meter, _ = load_fit(fit)
    cases = []
    root = ROOT / "growing" if growing else ROOT
    for file in sorted((root / "histories").glob("*.npz")):
        with np.load(file) as h, np.load(root / "md" / file.name) as a:
            if f"x{lead}" not in h:
                continue
            assert h["source"] == a["source"] and h["seed"] == a["seed"]
            assert int(a["seed"]) not in {s["seed"] for s in ck["sources"] + sc["sources"]}
            k = int(a["event30"]) - lead
            assert k >= 0
            ticks = h[f"ticks{lead}"]
            np.testing.assert_array_equal(ticks, a["ticks"][k : k + 17])
            check_clock(a["ticks"][k : k + 17 + lead], float(a["md_step_ps"]))
            cases.append((file.name, h[f"x{lead}"], float(a["pitch_r0"]), ticks))
    torch.manual_seed(SEED + lead)
    for start in range(0, len(cases), 12):
        batch = cases[start : start + 12]
        x = torch.tensor(np.stack([v for _, v, _, _ in batch]), device="cuda").float()
        pitch = torch.tensor([p for _, _, p, _ in batch], device="cuda")
        all_scores = {k: v.cpu().numpy() for k, v in prefix_scores(meter, x).items()}
        # Predictions at first onset and 1 and 5 ps into subsequent growth.
        maps = []
        for y, _, _, _ in simulate(
            model,
            x,
            pitch,
            lead + 50,
            draws=DRAWS,
            chunk=16,
            collective=slow,
            collective_seed=((SEED + lead) ^ 0x5854) + start,
        ):
            maps.append(meter(y, 2048)[..., 1:3].mean(1))
        m = torch.cat(maps, 1)[:, [lead - 1, lead + 9, lead + 49]].cpu().numpy()
        assert np.isfinite(m).all()
        for i, (name, _, _, ticks) in enumerate(batch):
            output(
                root / "near" / str(fit) / str(lead) / name,
                **timing(16, lead + 50),
                lead=lead,
                lead_ps=lead * STEP_PS,
                history_ticks=ticks,
                fit=fit,
                draws=DRAWS,
                fields=m[i],
                **{k: v[i] for k, v in all_scores.items()},
            )
    print("near", fit, lead, len(cases), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for arg in sys.argv[1:]:
        seed, test = arg.split("-")
        if test in ("Al", "Ni"):
            free(int(seed), test)
        else:
            near(int(seed), int(test.removeprefix("grow")), test.startswith("grow"))
