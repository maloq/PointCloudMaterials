"""Direct labels on generated atomic coordinates. TTT is an evaluation only."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from tools.growth.report import temperature_table
from tools.liquid.local_70_30 import _onsets

from . import NAME, STEP_PS, HISTORY, HORIZON, timing
from .data import load, records
from .neighbors import image, radius_graph, spacing, gather
from .simulate import Simulator
from .train import restore, sha


def label(q, box, material, method):
    if method == "steinhardt":
        from tools.liquid.gpu_labels import label_trajectory

        values, _ = label_trajectory(
            q, box, material, 8, batch_frames=256, atom_budget=524288, device=q.device,
            return_local=False,
        )
    elif method == "ptm":
        from tools.liquid.ptm_labels import label_trajectory_ptm

        values, _ = label_trajectory_ptm(q.cpu().numpy(), box.cpu().numpy(), material, 8)
        values = torch.from_numpy(values)
    else:
        raise ValueError(method)
    values = values[:, [0, 4, 6]]
    return {k: int(v) for k, v in _onsets(values, q.shape[1]).items()}


def diagnostics(x, xyz, vel, cell):
    # Lab units. Displacements exclude the affine motion of the NPT box.
    q = xyz / cell[:, :, None]
    ref_q = x[HISTORY:, :-1, :3] / x[HISTORY:, -1:, :3]
    ref_v = x[HISTORY + 1 :, :-1, 3:]
    path = torch.cat((ref_q[:1].expand(len(q), -1, -1)[:, None], q), 1)
    md_disp = (image(ref_q.diff(dim=0)) * x[HISTORY + 1 :, -1:, :3]).cumsum(0)
    pred_disp = (image(path.diff(dim=1)) * cell[:, :, None]).cumsum(1)
    n = q.size(2)
    result = {}
    for step in sorted({i for i in [1, 16, 80, 240, q.size(1)] if i <= q.size(1)}):
        t = step - 1
        v = vel[:, t]
        xhat = pred_disp[:, t]
        y = md_disp[t]
        idx, over = radius_graph(q[:, t])
        diff = image(gather(q[:, t], idx) - q[:, t, :, None])
        d2 = diff.square().sum(-1)
        self_mask = idx == torch.arange(n, device=q.device)[None, :, None]
        dist = d2.masked_fill(self_mask, float("inf")).amin(-1).sqrt() / spacing(n)
        result[f"min_pair_rnn_{step}"] = dist.min()
        result[f"fraction_under_065rnn_{step}"] = (dist < 0.65).float().mean()
        result[f"overflow_{step}"] = over.float()
        result[f"msd_A2_{step}"] = xhat.square().sum(-1).mean()
        result[f"md_msd_A2_{step}"] = y.square().sum(-1).mean()
        result[f"v2_ratio_{step}"] = v.square().mean() / ref_v[t].square().mean()
        result[f"box_ratio_{step}"] = cell[:, t].mean() / x[HISTORY + step, -1, :3].mean()
        if step == 1:
            result["next_v_mse"] = (v.mean(0) - ref_v[0]).square().mean()
            result["next_v_zero_mse"] = ref_v[0].square().mean()
            result["next_dx_mse_A2"] = (xhat.mean(0) - y).square().mean()
            result["next_dx_zero_mse_A2"] = y.square().mean()
            result["next_dx_ballistic_mse_A2"] = (STEP_PS * x[HISTORY, :-1, 3:] - y).square().mean()
    return dict(zip(result, torch.stack(list(result.values())).tolist()))


@torch.no_grad()
def evaluate(
    folder,
    weights,
    out,
    *,
    draws=16,
    method="steinhardt",
    steps=HORIZON,
    limit=None,
    device="cuda",
    save_first=False,
    check=False,
    slow_root=None,
):
    if not (1 <= draws and 5 <= steps <= HORIZON):
        raise ValueError("Invalid draw count or horizon")
    model, ck = restore(weights, device)
    if ck["manifest_sha256"] != sha(folder / "manifest.json"):
        raise ValueError("Changed inputs or split")
    source = ck.get("material")
    projection = None
    slow_path = (slow_root or Path("slow")) / f"{source}.pt"
    if slow_root is not None or (source and slow_path.is_file()):
        from . import slow

        projection = slow.read(slow_path, ck, device)
    rows = records(folder, "test", source)
    if set(ck["train_parents"]) != {r["parent"] for r in records(folder, "train", source)}:
        raise ValueError("Wrong set of training parents")
    if limit is not None:
        rows = [
            r
            for m, target in (("Al", 330), ("Ni", 900))
            for r in sorted(
                (r for r in rows if r["material"] == m), key=lambda x: abs(x["T"] - target)
            )[:limit]
        ]
    sim = Simulator(model)
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        name=NAME,
        version=ck["version"],
        weights=sha(weights),
        update=ck["update"],
        trained_steps=ck["forecast_steps"],
        trained_ps=ck["forecast_ps"],
        seed=ck["seed"],
        trained_on=source or "Al+Ni",
        split="test",
        draws=draws,
        label_source=method,
        **timing(HISTORY, steps),
    )
    clock = time.perf_counter()
    if projection is not None:
        metadata.update(
            slow_sha=sha(slow_path), slow_lag_steps=slow.LAG, slow_lag_ps=slow.LAG * STEP_PS
        )
    onset, diagnostics_rows = [], []
    censor = steps - 4
    for i, r in enumerate(rows):
        info = dict(parent=r["parent"], material=r["material"], temperature=r["T"], **metadata)
        x = torch.tensor(load(folder, r)[: HISTORY + 1 + steps], device=device)
        history = x[: HISTORY + 1].unsqueeze(0).expand(draws, -1, -1, -1)
        species = torch.full((draws,), int(r["material"] == "Ni"), device=device)
        seed = ck["seed"] + r["parent"]
        if check and (i == 0 or rows[i - 1]["material"] != r["material"]):
            a = sim(history, species, 32, seed)
            b = Simulator(model, graphs=False)(history, species, 32, seed)
            for u, v in zip(a, b):
                torch.testing.assert_close(u, v, rtol=2.0e-5, atol=2.0e-5)
            print("Inference parity", r["material"], flush=True)
        xyz, vel, cell = sim(history, species, steps, seed)
        if save_first and not any(rr["material"] == r["material"] for rr in rows[:i]):
            np.savez(
                out / f"{r['parent']}_draw0.npz",
                positions_A=xyz[0].cpu().numpy(),
                velocities_A_ps=vel[0].cpu().numpy(),
                box_A=cell[0].cpu().numpy(),
                time_ps=STEP_PS * np.arange(1, steps + 1),
                atom_id=np.arange(1, r["n"] + 1),
                metadata=json.dumps(info),
            )
        diag = diagnostics(x, xyz, vel, cell)
        if projection is not None:
            diag.update(slow.diagnostics(projection, x, xyz, vel, cell))
        diagnostics_rows.append(dict(**info, **diag))
        if not np.isfinite(list(diag.values())).all() or any(
            v for k, v in diag.items() if k.startswith("overflow")
        ):
            raise FloatingPointError("Invalid physical diagnostics")
        truth = label(x[HISTORY + 1 :, :-1, :3], x[HISTORY + 1 :, -1, :3], r["material"], method)
        if method == "steinhardt":
            from tools.liquid.gpu_labels import label_trajectories

            values = label_trajectories(xyz, cell, r["material"], 8)
            times = _onsets(values[..., [0, 4, 6]], xyz.size(2))
            times = dict(zip(times, torch.stack(list(times.values())).cpu().numpy(), strict=True))
        else:
            rows_ptm = [label(p, b, r["material"], method) for p, b in zip(xyz, cell)]
            times = {key: np.array([a[key] for a in rows_ptm]) for key in truth}
        for event, actual in truth.items():
            hits = times[event]
            rate = float(np.mean(hits > 0))
            onset.append(
                dict(
                    **info,
                    meter="atoms",
                    event=event,
                    truth=int(actual > 0),
                    truth_ps=STEP_PS * (actual if actual > 0 else censor),
                    estimate_ps=STEP_PS * np.where(hits > 0, hits, censor).mean(),
                    pred=rate,
                    fp=rate * (actual < 0),
                    miss=(1 - rate) * (actual > 0),
                    first=float((hits == 1).mean()),
                    times=json.dumps(hits.tolist()),
                )
            )
        if i % 5 == 0 or i + 1 == len(rows):
            print(
                i + 1,
                "of",
                len(rows),
                "sec",
                time.perf_counter() - clock,
                "next dx MSE",
                diag["next_dx_mse_A2"],
                flush=True,
            )
            pd.DataFrame(diagnostics_rows).to_csv(out / "dynamics.csv", index=False)
            pd.DataFrame(onset).to_csv(out / "parents.csv", index=False)
    if limit is None:
        points, scores = temperature_table(pd.DataFrame(onset))
        for df, path in [(points, "points.csv"), (scores, "scores.csv")]:
            df.assign(**metadata).to_csv(out / path, index=False)
        print(scores[scores.event == "core30"].to_string(index=False), flush=True)
    (out / "done.json").write_text(json.dumps(dict(**metadata, parents=len(rows)), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=Path("r20"))
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--draws", type=int, default=16)
    cli.add_argument("--method", choices=("steinhardt", "ptm"), default="steinhardt")
    cli.add_argument("--steps", type=int, default=HORIZON)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--save-first", action="store_true")
    cli.add_argument("--slow-root", type=Path, help="Require a frozen per-material tICA basis")
    evaluate(**vars(cli.parse_args()))
