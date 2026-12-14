"""Diagnostic only. Fix the sampled local field and advance the slow factors alone."""

import numpy as np
from pathlib import Path
import torch
from fibwm import timing, STEP_PS
from fibwm.collective import measure, realize, restore_collective
from fibwm.train import restore
from tools.kinetics.simulate import histories
from ttt.meter import restore_meter


@torch.inference_mode()
def run(seed):
    local = Path("kinetics") / ("dense" if seed == 42 else f"dense-{seed}")
    model, ck = restore(local / "weights.pt", "cuda")
    slow, sc = restore_collective(f"slow/scalar-{seed}/weights.pt", "cuda")
    meter = restore_meter("study/meter-joint.pt", ck["sources"], "cuda")
    out = Path(f"slow/scalar-{seed}/frozen/holds/blind")
    out.mkdir(exist_ok=True, parents=True)
    for mat in ("Ni", "Al"):
        cases = histories(mat, ck, "blind")
        assert all(a["seed"] not in {s["seed"] for s in sc["sources"]} for _, a, _ in cases)
        draws = 8
        steps = (2000 if mat == "Ni" else 1000) - 16
        torch.manual_seed(2681)
        x = (
            torch.tensor(np.stack([v for v, a, t in cases]), device="cuda")
            .float()
            .repeat_interleave(draws, 0)
        )
        pitch = torch.tensor([a["pitch_r0"] for v, a, t in cases], device="cuda").repeat_interleave(
            draws
        )
        state, r0, env = model.initialize(x, pitch)
        initial = model.decode(state)
        torch.cuda.manual_seed(2681 ^ 0x5854)
        mode, gs, ge = slow.initialize(measure(x))
        moments, _ = slow.advance(mode, steps)
        predictions = []
        for m in moments.split(32, 1):
            y = realize(initial[:, None], m)
            predictions.append((meter(y, 2048)[..., 1].sum(-1) / 2048).cpu())
        generated = torch.cat(predictions, 1).view(len(cases), draws, steps).numpy()
        with (out / (mat + ".npz")).open("xb") as f:
            np.savez(
                f,
                **timing(16, steps),
                time_ps=np.arange(1, steps + 1) * STEP_PS,
                group="blind",
                draws=draws,
                draw_seed=2681,
                generated=generated,
                parents=[a["seed"] for v, a, t in cases],
                source=[a["source"] for v, a, t in cases],
                md_step_ps=[a["md_step_ps"] for v, a, t in cases],
                history_ticks=np.stack([t for v, a, t in cases]),
                state_bpc=r0.total.mean(-1).view(-1, draws, 1).cpu().numpy(),
                env_bits=env.view(-1, draws).cpu().numpy(),
                global_state_bits=gs.view(-1, draws).cpu().numpy(),
                global_env_bits=ge.view(-1, draws).cpu().numpy(),
                op_bpc_step=np.zeros((len(cases), 1, 1, 1)),
            )
        print(out, mat, flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for seed in (42, 137, 777):
        run(seed)
