"""Compare both reference prices on the exact same stochastic states."""

from dataclasses import replace
from pathlib import Path
import torch
from fibwm import timing
from fibwm.train import restore, WorldModel
from fibwm.simulate import rate_vector
from ttt.evaluate import table
from tools.pilot.free import histories, DRAWS


@torch.inference_mode()
def measure(tag):
    model, ck = restore(tag / "weights.pt", "cuda")
    alt = replace(
        model.cfg,
        reference="persistence" if model.cfg.reference == "independent" else "independent",
    )
    other = WorldModel(alt).cuda().eval()
    other.load_state_dict(model.state_dict())
    batches = [histories(mat, ck) for mat in ("Ni", "Al")]
    x = torch.cat([v[0] for v in batches])
    p = torch.cat([v[1] for v in batches])
    meta = sum((v[2] for v in batches), [])
    torch.manual_seed(9317)
    state, rs, env = model.initialize(x.repeat_interleave(DRAWS, 0), p.repeat_interleave(DRAWS))
    pairs = []
    for k in range(80):
        new, rate = model.step(state)
        # KL at a fixed state only depends on the posterior parameters.
        _, rate2 = other.step(state, sample=False)
        rates = {model.cfg.reference: rate, alt.reference: rate2}
        pairs.append(
            torch.stack([rate_vector(rates[x]) for x in ("independent", "persistence")], -1)
        )
        state = new
    rates = torch.stack(pairs).mean(0).unflatten(0, (len(meta), DRAWS)).mean(1)
    output = []
    for a, r in zip(meta, rates.cpu().numpy()):
        output.append(
            dict(
                tag=tag.name,
                parent=a["seed"],
                **timing(x.shape[1], 80),
                draws=DRAWS,
                reference=model.cfg.reference,
                independent=r[:, 0].sum(),
                persistence=r[:, 1].sum(),
                memory_independent=r[2, 0],
                memory_persistence=r[2, 1],
            )
        )
    return output


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    rows = []
    for f in sorted(Path("study").glob("*/finished")):
        rows.extend(measure(f.parent))
        print(f.parent, flush=True)
    table("prices.csv", rows)
