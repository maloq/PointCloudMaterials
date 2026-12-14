"""Translate latent blocks in the observed state while fixing weights and all random draws."""

from pathlib import Path
import numpy as np
import torch
import sys
from fibwm.simulate import simulate
from fibwm.codes import DIMS
from tools.spatial.replay import load_fit, ROOT, SEED, DRAWS, output


class Translated:
    """Only alter the initial state, without changing its marginal spatial spectrum."""

    def __init__(self, model, blocks):
        self.model = model
        self.blocks = blocks
        self.step = model.step
        self.decode = model.decode

    def initialize(self, *args, **kwargs):
        state, r0, env = self.model.initialize(*args, **kwargs)
        z = state.z
        g = state.geometry.side
        parts = z.split(self.model.cfg.layout, -1)

        def shifted(part):
            grid = part.unflatten(-2, (g, g, g))
            return grid.roll((g // 2,) * 3, (-4, -3, -2)).flatten(-4, -2)

        if isinstance(self.blocks, str):
            operation, scope = self.blocks.split("_")
            transformed = []
            for j, v in enumerate(parts[2].split(DIMS, -1)):
                if (scope == "six" and j != 4) or (scope == "rest" and j == 4):
                    transformed.append(v)
                    continue
                moved = shifted(v)
                r = v.norm(dim=-1, keepdim=True)
                q = moved.norm(dim=-1, keepdim=True)
                if operation == "direction":
                    u = moved * (r / q.clamp_min(1.0e-12))
                elif operation == "length":
                    u = v * (q / r.clamp_min(1.0e-12))
                else:
                    u = moved
                transformed.append(u)
            new = torch.cat((*parts[:2], *transformed), -1)
        else:
            new = torch.cat(
                [shifted(v) if i in self.blocks else v for i, v in enumerate(parts)], -1
            )
        return state._replace(z=new), r0, env


@torch.inference_mode()
def run(fit, lead, detail=False):
    root = ROOT / "growing"
    model, ck, slow, sc, meter, _ = load_fit(fit)
    cases = []
    for path in sorted((root / "histories").glob("*.npz")):
        with np.load(path) as h, np.load(root / "md" / path.name) as a:
            if f"x{lead}" not in h:
                continue
            assert h["source"] == a["source"] and h["seed"] == a["seed"]
            assert int(a["seed"]) not in {s["seed"] for s in ck["sources"] + sc["sources"]}
            cases.append((path.name, h[f"x{lead}"], float(a["pitch_r0"])))
    torch.manual_seed(SEED + lead)
    for start in range(0, len(cases), 12):
        batch = cases[start : start + 12]
        x = torch.tensor(np.stack([v for _, v, _ in batch]), device="cuda").float()
        p = torch.tensor([v for _, _, v in batch], device="cuda")
        state = torch.cuda.get_rng_state()
        result = {}
        variants = [
            ("full", ()),
            ("memory", (2,)),
            ("fast", (1,)),
            ("scalars", (0,)),
            ("angles", (1, 2)),
            ("no_drive", ()),
        ]
        if detail:
            variants = [("full", ())] + [
                (k, k)
                for k in (
                    "direction_all",
                    "length_all",
                    "direction_six",
                    "length_six",
                    "both_six",
                    "both_rest",
                )
            ]
        for name, blocks in variants:
            torch.cuda.set_rng_state(state)
            # For 'no_drive', the slow RNG was isolated in replay as well.
            channel = None if name == "no_drive" else slow
            for i, (y, _, _, _) in enumerate(
                simulate(
                    Translated(model, blocks),
                    x,
                    p,
                    lead + 50,
                    draws=DRAWS,
                    chunk=16,
                    collective=channel,
                    collective_seed=((SEED + lead) ^ 0x5854) + start,
                )
            ):
                if (i + 1) * 16 == lead:
                    result[name] = meter(y, 2048)[..., 2].mean(1)[:, -1].cpu().numpy()
                    if name == "full":
                        q = y[:, :, -1, :, :, 28:41]
                        result["decoded_q6"] = q[..., 1, :].mean(1).norm(dim=-1).cpu().numpy()
                        result["decoded_power"] = q[..., 1, :].norm(dim=-1).mean(1).cpu().numpy()
                if name != "full" and (i + 1) * 16 >= lead:
                    break
            if name == "full":
                after = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(after)
        for i, (file, _, _) in enumerate(batch):
            with np.load(root / "near" / str(fit) / str(lead) / file) as ref:
                np.testing.assert_allclose(
                    result["full"][i], ref["fields"][0, :, 1], rtol=2.0e-5, atol=2.0e-6
                )
        output(
            root / ("decompose" if detail else "shifts") / f"{fit}-{lead}-{start}.npz",
            **result,
            fit=fit,
            lead=lead,
            lead_ps=lead * 0.1,
            history_fields=16,
            history_ps=1.6,
            step_ps=0.1,
            parents=[int(Path(f).stem) for f, _, _ in batch],
        )
    print("verified", fit, lead, len(cases), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for fit in (42, 137, 777):
        run(fit, int(sys.argv[1]), "--detail" in sys.argv)
