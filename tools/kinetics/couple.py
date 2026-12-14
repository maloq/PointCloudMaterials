"""Identify the local response to slow modes using the same unlabeled training MD."""

from pathlib import Path
import hashlib
import sys
import torch
from fibwm.data import load
from fibwm.train import restore
from fibwm.collective import measure
from fibwm.joint import regression


@torch.inference_mode()
def fit(seed, *, local=None, root=None, base=None, sources=None, loader=load):
    root = root or Path("slow") / f"coupled-{seed}"
    root.mkdir(exist_ok=True, parents=True)
    if (root / "weights.pt").exists():
        return
    local = local or Path("kinetics") / ("dense" if seed == 42 else f"dense-{seed}") / "weights.pt"
    base = base or Path("slow") / f"scalar-{seed}" / "weights.pt"
    ck = torch.load(base, weights_only=True, map_location="cpu")
    model, fast = restore(local, "cuda", unit=ck.get("time_unit", "ps"))
    assert fast["seed"] == ck["seed"] == seed
    assert fast["history_fields"] == ck["history_fields"] == 16
    state = []
    y = []
    seen = set()
    for path in sorted(Path("dense").glob("*/train/*/fields.npz") if sources is None else sources):
        x, a, _ = loader(path, training=True)
        assert a["seed"] in {s["seed"] for s in fast["sources"]}
        seen.add(a["seed"])
        # One sliding window per saved step. No PTM, future states or temperatures.
        obs = torch.as_tensor(x[0], device="cuda").float()
        y.append(measure(obs[15:]))
        for frames in obs.unfold(0, 16, 1).movedim(-1, 1).split(64):
            z, _, _, _ = model.encoder(model.normalize(frames), False)
            state.append(model.operator.coarse(z))
    assert seen == {s["seed"] for s in fast["sources"]}
    tensors = regression(y, state)
    ck["feedback"] = {k: v.cpu() for k, v in tensors.items()}
    ck["local_sha256"] = hashlib.sha256(local.read_bytes()).hexdigest()
    ck["response_parents"] = sorted(seen)
    torch.save(ck, root / "weights.tmp")
    (root / "weights.tmp").replace(root / "weights.pt")
    print(root, sum(map(len, y)), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for seed in sys.argv[1:]:
        fit(int(seed))
