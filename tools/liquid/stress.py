"""Audit full gradients at long horizons from identical observed prefixes, without optimization."""
from pathlib import Path
import json
import torch
from fibwm import timing
from fibwm.train import restore,objective,Beta
from fibwm.data import load

P=Path("liquid")
if __name__=="__main__":
    torch.cuda.set_per_process_memory_fraction(.12)
    cases=["ni2048-T1100-melt01","Al-rho0.00-T450-p02"]
    items=[load(next(Path("dense").glob("*/train/"+s+"/fields.npz")),training=True) for s in cases]
    x=torch.stack([torch.tensor(item[0][0,:976],dtype=torch.float32,device="cuda") for item in items])
    pitch=x.new_tensor([item[1]["pitch_r0"] for item in items])
    with (P/"long-gradient.jsonl").open("w") as log:
        for tag in ("cap-777","white-777","cap-137","white-137"):
            ck=json.loads((P/"pilots"/tag/"ready.json").read_text())
            m,meta=restore(ck["checkpoint"],"cuda")
            assert set(cases)<={i["source"] for i in meta["sources"]}
            m.train()
            for n in (80,240,480,960):
                torch.manual_seed(4801)
                m.zero_grad(set_to_none=True)
                stats=objective(m,x[:,:16+n],pitch,16,Beta(operator=0.),correlation_weight=.3,
                                checkpoint_steps=16)
                stats[0].backward()
                norm=torch.stack([p.grad.double().norm() for p in m.parameters() if p.grad is not None]).norm()
                ok=bool(torch.isfinite(norm) and torch.isfinite(stats).all())
                print(json.dumps(dict(**timing(16,n),arm=tag,sources=cases,finite=ok,
                                      gradient=float(norm) if ok else None,
                                      loss=float(stats[0].detach()) if ok else None),allow_nan=False),
                      file=log,flush=True)
                print(tag,n,norm.item(),flush=True)
                del stats
