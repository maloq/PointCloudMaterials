"""Intervention at a single training update. Same weights, windows, and noise in each pair."""
import json
from pathlib import Path
import torch
from fibwm.model import Config, WorldModel
from fibwm.train import Beta, objective, training_panels, clip_gradients
from tools.motion.modes import inputs

P=Path("liquid")
paths,loader=inputs("metals")
specs,groups=training_panels(paths,"cpu",loader)
data=[]
for source in ("base","cap"):
    folder=P/"pilots"/(source+"-777")
    ckpt=Path(json.loads((folder/"ready.json").read_text())["checkpoint"])
    ck=torch.load(ckpt.with_name("before-1902.pt"),map_location="cpu",weights_only=True)
    assert ck["metadata"]["sources"]==specs and ck["steps"]==80 and ck["side"]==8
    windows=[groups[8][i][0][r,t:t+96] for i,r,t in ck["batch_indices"]]
    pitch=torch.tensor([groups[8][i][1] for i,r,t in ck["batch_indices"]],device="cuda")
    x=torch.stack(windows).float().cuda()
    for cap in (False,True):
        cfg=Config(**dict(ck["metadata"]["config"],cap_only=cap))
        m=WorldModel(cfg).cuda()
        m.load_state_dict(ck["model"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        loss=objective(m,x,pitch,16,Beta(operator=0.),correlation_weight=.3)
        loss[0].backward()
        norm=clip_gradients(m.parameters())
        row=dict(weights=source,cap=cap,grad=float(norm),loss=float(loss[0].detach()),
                 bits=float(loss[5].detach()),update=1902,seed=777,step_ps=.1,
                 history_fields=16,history_ps=1.6,forecast_ps=8.,forecast_steps=80)
        print(row,flush=True)
        data.append(row)
        del loss,m
(P/"replay.json").write_text(json.dumps(data,indent=2))
