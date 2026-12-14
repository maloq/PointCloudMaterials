"""Free-running 0.1 ps TTT with frozen readers. No measurement feeds into the step."""
from pathlib import Path
import json
import re
import time
import numpy as np
import pandas as pd
import torch

from fibwm import timing
from fibwm.data import check_clock,load
from fibwm.train import restore
from tools.growth import readout
from tools.growth.reference import COLUMNS
from tools.growth.report import endpoints, temperature_table
from tools.liquid import meter
from ttt.meter import restore_meter

P=Path("liquid")
STEPS=960
CLOCK=timing(16,STEPS)
OBS=("spatial",)+COLUMNS


def records(panel):
    if panel=="legacy":
        for path in sorted(Path("growth/reference/test").glob("*.npz")):
            with np.load(path) as a, np.load(Path("information/prefix")/path.name) as p:
                check_clock(a["ticks"],a["md_step_ps"])
                assert a["split"]=="test" and a["step_ps"]==p["step_ps"]==.1
                assert int(a["parent"])==int(p["parent"])==int(path.stem)
                assert a["history_fields"]==p["history_fields"]==16 and a["forecast_steps"]==960
                assert list(a["columns"])==list(COLUMNS) and np.isclose(p["pitch"],a["pitch"])
                temp=int(re.search(r"-T(\d+)",str(a["source"])).group(1))
                yield (int(a["parent"]),str(a["material"]),temp,p["start"],float(p["pitch"]),
                       a["targets"][16:],None,False)
    elif panel=="valid":
        for r in json.loads((P/"data.json").read_text()):
            if r["pool"]!="valid":continue
            i=r["parent"]
            x,meta,ticks=load(P/"fields"/f"{i}.npz")
            assert meta["split"]=="test" and meta["seed"]==i
            with np.load(P/"packets"/f"{i}.npz") as a:
                np.testing.assert_array_equal(ticks[0],a["timesteps"])
                yield (i,r["material"],r["T"],x[0,:16].copy(),meta["pitch_r0"],
                       a["targets"][217:1177],a["local"][16:],bool(r["strict"]))
    else:raise ValueError(panel)


def readers(ck,device):
    # The legacy readers are always frozen on their original 18-source cohort.
    # A model trained on the extended pool must also contain these parents.
    seeds=torch.load("growth/structural.pt",weights_only=True,map_location="cpu")["sources"]
    assert set(seeds)<={s["seed"] for s in ck["sources"]}
    old=[dict(seed=s) for s in seeds]
    return (restore_meter("rate/spatial.pt",old,device).eval().requires_grad_(False),
            readout.restore(device,old))


def onset(x,n,window=True):
    if window:
        hit=np.lib.stride_tricks.sliding_window_view(x>=n,5,axis=-1).all(-1)
    else:
        hit=x[...,4:]>=n
    return np.where(hit.any(-1),hit.argmax(-1)+1,-1)


def labels(y,keys):
    out=endpoints(y,keys)
    for k in (8,15):
        out["structural",f"core{k}"]=onset(y[...,keys.index("core5")],k,False)
    return out


def point(row,meter_name,event,pred,truth):
    q=np.asarray(pred)
    actual=int(truth)
    rate=(q>0).mean()
    return dict(**row,meter=meter_name,event=event,truth=int(actual>0),
                truth_ps=.1*(actual if actual>0 else 956),pred=rate,
                estimate_ps=.1*np.where(q>0,q,956).mean(),first=(q==1).mean(),
                fp=float(rate*(actual<0)),miss=float((1-rate)*(actual>0)),
                **{f"prob_{n}ps":((q>0)&(q+4<=10*n)).mean() for n in (8,24,48,96)})


@torch.inference_mode()
def simulate(model,group,spatial,structural,local,draws,key,device):
    torch.manual_seed(key)
    x=torch.tensor(np.stack([v[3] for v in group]),dtype=torch.float32,device=device).repeat_interleave(draws,0)
    pitch=x.new_tensor([v[4] for v in group]).repeat_interleave(draws)
    state,s0,e0=model.initialize(x,pitch)
    geo=state.geometry
    past=x[:,-4:].clone()
    outputs,links,rates,ref=[],[],[],[]
    probes=(0,15,79,239,479,959)
    for i in range(0,STEPS,16):
        zs=[]
        for j in range(16):
            if i+j in probes:
                ref.append(model.operator.fixed_price(*state).mean(1))
            state,cost=model.step(state)
            zs.append(state.z)
            rates.append(cost.total.mean(1))
        z=torch.stack(zs,1)
        if model.cfg.micro_noise:
            # Keep the transition RNG stream identical when the observation head is on.
            with torch.random.fork_rng(devices=[z.device] if z.is_cuda else []):
                torch.manual_seed(key+100000+i)
                decoded=model.decode_latent(z,geo)
        else:
            decoded=model.decode_latent(z,geo)
        obs=decoded*model.scale+model.center
        hist=torch.cat((past,obs),1)
        past=obs[:,-4:]
        mass=spatial(obs,2048,geo)[...,1].sum(-1,keepdim=True)
        desc=readout.descriptors(hist,geo)
        outputs.append(torch.cat((mass,structural(desc)),-1))
        if local is not None:
            if isinstance(local, meter.Meter):
                features=local.inputs(hist,geo,features=desc)
                links.append(local.observe_features(features)[1].half())
            else:
                links.append(local.observe(hist,geo)[1].half())
    rt=torch.stack(rates,1)
    assert torch.isfinite(rt).all() and rt.max()<=model.cfg.bits+.003
    report=torch.stack((s0.total.mean(-1),e0,rt.mean(-1),torch.stack(ref,1).mean(-1),
                        rt[:,list(probes)].mean(-1)),-1)
    raw=torch.cat(outputs,1)
    assert torch.isfinite(raw).all() and torch.isfinite(report).all()
    result=raw.cpu().numpy().reshape(len(group),draws,STEPS,-1)
    graph=None
    if links:
        packed=torch.cat(links,1).reshape(-1,geo.side**3,3+len(meter.OFFSETS))
        if packed.is_cuda:
            graph=meter.components_gpu(packed,geo.side).cpu().numpy()
        else:
            graph=meter.components(packed.float().numpy(),meter.neighbors(geo.side))
        graph=graph.reshape(len(group),draws,STEPS,5)
    return result,report.unflatten(0,(len(group),draws)).mean(1).cpu().numpy(),graph


def evaluate(tag,path,panel="legacy",draws=4,connected=False,limit=None,device="cuda"):
    out=P/"eval"/tag/panel
    if (out/"done.json").is_file():return
    out.mkdir(exist_ok=True,parents=True)
    model,ck=restore(path,device)
    assert ck["step_ps"]==.1 and ck["history_fields"]==16 and ck["trained_steps"]>=80
    spatial,structural=readers(ck,device)
    local=meter.restore(device) if connected else None
    data=list(records(panel))
    assert len(data)==(104 if panel=="legacy" else 136)
    assert len({r[0] for r in data})==len(data)
    if panel=="valid":
        from collections import Counter
        assert set(Counter((r[1],r[2]) for r in data).values())=={8}
    assert not {r[0] for r in data}&{s["seed"] for s in ck["sources"]}
    if limit:data=data[:limit]
    rows,prices,sites=[],[],[]
    start=time.monotonic()
    size=max(1,32//draws)
    for offset in range(0,len(data),size):
        group=data[offset:offset+size]
        counts,bits,graph=simulate(model,group,spatial,structural,local,draws,71942+offset,device)
        for j,(parent,material,temp,_,_,truth,cell,strict) in enumerate(group):
            assert truth.shape==(960,7)
            meta=dict(parent=parent,material=material,temperature=temp,arm=tag,seed=ck["seed"],
                      panel=panel,strict=strict if panel=="valid" else None,draws=draws,**CLOCK)
            prices.append(dict(**meta,**dict(zip(("state_bits_per_site","env_bits","step_bits",
                                        "sample_fixed_bits","sample_step_bits"),bits[j]))))
            ref=labels(truth,COLUMNS)
            pred=labels(counts[j],OBS)
            extra={}
            if graph is not None:
                gr=graph[j]
                assert np.isfinite(gr).all()
                extra["graph"]=gr
                for cut in (1,5,10,20,50):
                    pred["graph",f"{cut}%"]=onset(gr[...,0],2048*cut/100)
                pred["graph","largest30"]=onset(gr[...,1],30)
                for k in (8,15,30):
                    # The survival head itself looks back five frames. Require
                    # five consecutive connected predictions, also save the
                    # single-confirmation proxy under its own name.
                    pred["graph",f"core{k}"]=onset(gr[...,2],k)
                    pred["graph_single",f"core{k}"]=onset(gr[...,2],k,False)
                if cell is not None:
                    # Localization proxy, dense cell of persistent atoms at own confirmation.
                    actual=int(ref["structural","core30"])
                    if actual>0:
                        target=int(cell[actual+3,:,1].argmax())
                        for d,hit in enumerate(pred["graph","core30"]):
                            guess=int(gr[d,hit+3,4]) if hit>0 else -1
                            dist=None
                            if guess>=0:
                                diff=np.abs(np.subtract(np.unravel_index(target,(8,)*3),np.unravel_index(guess,(8,)*3)))
                                dist=float(np.linalg.norm(np.minimum(diff,8-diff)))
                            sites.append(dict(**meta,draw=d,target=target,guess=guess,periodic_distance=dist))
            for (name,event),v in pred.items():
                rows.append(point(meta,name,event,v,ref["structural",event]))
            np.savez_compressed(out/f"{parent}.npz",counts=counts[j],columns=OBS,**extra,
                                **{k:v for k,v in meta.items() if v is not None})
        print("TTT",tag,panel,offset+len(group),round(time.monotonic()-start,1),flush=True)
    frame=pd.DataFrame(rows)
    points,summary=temperature_table(frame)
    for fname,df in (("parents",frame),("points",points),("scores",summary),("prices",pd.DataFrame(prices))):
        df.to_csv(out/(fname+".csv"),index=False)
    if sites:pd.DataFrame(sites).to_csv(out/"sites.csv",index=False)
    done=dict(**CLOCK,draws=draws,parents=len(data),tag=tag,checkpoint=str(path),
              trained_steps=ck["trained_steps"],trained_ps=ck["trained_ps"],connected=connected)
    (out/("smoke.json" if limit else "done.json")).write_text(json.dumps(done,indent=2))
