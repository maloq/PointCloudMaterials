"""Audit connected estimates on MD holdouts and store the curves before use on rollouts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from fibwm.data import load
from fibwm.geometry import geometry
from tools.liquid import meter
from tools.liquid.evaluate import labels, onset, point, temperature_table, COLUMNS, CLOCK, P


@torch.inference_mode()
def validate(rows,device="cuda"):
    m=meter.restore(device)
    comparison=[]
    cells=[]
    out=P/"meter"
    out.mkdir(exist_ok=True)
    for r in rows:
        if r["pool"]!="valid":continue
        parent=r["parent"]
        x,meta,ticks=load(P/"fields"/f"{parent}.npz")
        assert meta["split"]=="test" and meta["seed"]==parent
        with np.load(P/"packets"/f"{parent}.npz") as a:
            np.testing.assert_array_equal(ticks[0],a["timesteps"])
            target=a["targets"][217:1177]
            truth=a["local"][16:]
        hist=torch.tensor(x,dtype=torch.float32,device=device)
        geo=geometry(8,hist.new_tensor([meta["pitch_r0"]]),3.6,2.8,.75)
        y=torch.cat([m.observe(hist[:,i-4:i+32],geo)[1] for i in range(16,976,32)],1)
        local=y[0].cpu().numpy()
        est=meter.components(local,meter.neighbors())
        assert len(est)==len(target)==960 and np.isfinite(est).all()
        ref=labels(target,COLUMNS)
        for k in (8,15,30):
            pred=onset(est[:,2],k)
            info=dict(parent=parent,material=r["material"],temperature=r["T"],**CLOCK)
            comparison.append(point(info,"graph",f"core{k}",pred,ref["structural",f"core{k}"]))
            comparison.append(point(info,"graph_single",f"core{k}",onset(est[:,2],k,False),ref["structural",f"core{k}"]))
        for cut in (1,5,10,20,50):
            pred=onset(est[:,0],2048*cut/100)
            comparison.append(point(info,"graph",f"{cut}%",pred,ref["structural",f"{cut}%"]))
        cells.append(dict(**info,local_mass_mae=np.mean(np.abs(truth[...,0]-local[...,0])),
                          largest_mae=np.mean(np.abs(est[:,1]-target[:,4])),
                          core_mae=np.mean(np.abs(est[:,2]-target[:,6]))))
        np.savez_compressed(out/f"{parent}.npz",**info,predicted=est,target=target)
    assert len(cells)==136
    a=pd.DataFrame(comparison)
    a.to_csv(out/"parents.csv",index=False)
    points,scores=temperature_table(a)
    points.to_csv(out/"points.csv",index=False)
    scores.to_csv(out/"scores.csv",index=False)
    pd.DataFrame(cells).to_csv(out/"checks.tmp",index=False)
    (out/"checks.tmp").replace(out/"checks.csv")
    print("Validated on",len(cells),"untouched parents",flush=True)


if __name__=="__main__":
    validate(json.loads((P/"data.json").read_text()))
