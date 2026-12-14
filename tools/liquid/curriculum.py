"""Full BPTT with matched optimizer updates and full origin coverage."""
from pathlib import Path
import json
import time
import torch
import numpy as np
from fibwm import timing
from fibwm.data import FORMAT
from fibwm.model import WorldModel
from fibwm.train import Beta, objective, training_panels, clip_gradients, METRICS
from fibwm.graph import GraphStep
from tools.liquid.pilot import P, config


def schedule(horizon,updates=200):
    if horizon not in (80,240,480,960):
        raise ValueError(horizon)
    if updates<1:raise ValueError(updates)
    # Hold optimizer count and LR fixed. Record the different compute budgets.
    stages=[(16,1200,8,"local"),(80,240,4,"mixed")]
    for h in (80,240,480,960):
        n=min(horizon,h)
        stages.extend([(16,32,8,"local"),(n,updates,2,"origin")])
    return stages


class Sampler:
    """Choose material, temperature and independent parent, then a past-only origin."""
    def __init__(self,items,specs,seed,*,strict_origin=False,precursor=False):
        if strict_origin and precursor:raise ValueError("Choose one origin criterion")
        self.items=items
        self.rng=np.random.default_rng(seed)
        self.groups={}
        self.origin_groups={}
        self.origins=[]
        self.coverage=[]
        for i,sp in enumerate(specs):
            r=json.loads((P/"fields"/f"{sp['seed']}.json").read_text())
            assert r["split"]=="train" and r["parent"]==sp["seed"]
            self.groups.setdefault(r["material"],{}).setdefault(r["T"],[]).append(i)
            # Only the cooling and history are inspected. Keep failures to nucleate.
            if (not strict_origin or r["strict"]) and (not precursor or not r["pre8"]):
                self.origin_groups.setdefault(r["material"],{}).setdefault(r["T"],[]).append(i)
            with np.load(P/"packets"/f"{sp['seed']}.npz") as a:
                # The last observed field. No access to continuation or eventual outcome.
                self.origins.append(a["targets"][216:1177,0].astype(int))
        if self.groups.keys()!=self.origin_groups.keys():
            raise ValueError("Missing liquid origins for a training material")

    def begin_stage(self,kind,draws):
        self.coverage=[]
        if kind=="origin":
            eligible=[i for g in self.origin_groups.values() for ids in g.values() for i in ids]
            if draws>=len(eligible):
                self.coverage=self.rng.permutation(eligible).tolist()

    def indices(self,batch,steps,kind,balanced):
        rng=self.rng
        indices=[]
        groups=self.origin_groups if kind=="origin" else self.groups
        for j in range(batch):
            if kind=="origin" and self.coverage:
                i=self.coverage.pop()
            elif balanced:
                g=groups[rng.choice(list(groups))]
                i=int(rng.choice(g[rng.choice(list(g))]))
            else:
                i=int(rng.integers(len(self.items)))
            last=960-steps
            if kind=="origin":
                t=0
            elif not balanced:
                t=int(rng.integers(last+1))
            elif j%2==0:
                t=0
            else:
                mass=self.origins[i][:last+1]
                bins=np.digitize(mass,[1,21,103,1024])
                t=int(rng.choice(np.flatnonzero(bins==rng.choice(np.unique(bins)))))
            indices.append((i,t))
        return indices

    def batch(self,pairs,n,device):
        x=torch.stack([self.items[i][0][0,t:t+16+n] for i,t in pairs]).to(device,dtype=torch.float32)
        pitch=x.new_tensor([self.items[i][1] for i,t in pairs])
        return torch.cat((x.flatten(1),pitch[:,None]),-1)


def fit(tag,flags,seed,horizon,rows,balanced=True,device="cuda",stages=None,strict_origin=False,precursor=False):
    if (strict_origin or precursor) and not balanced:
        raise ValueError("Strict origins require the balanced sampler")
    dest=P/"long"/tag
    if (dest/"done.json").is_file():return dest/"weights.pt"
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    paths=[P/"fields"/f"{r['parent']}.npz" for r in rows]
    # Keep the bank on CPU so a full dataset fits alongside gradients on shared GPUs.
    specs,groups=training_panels(paths,"cpu")
    assert set(groups)=={8} and all(a["forecast_steps"]==960 for a in specs)
    sampler=Sampler(groups[8],specs,seed,strict_origin=strict_origin,precursor=precursor)
    origins=[specs[i]["seed"] for g in sampler.origin_groups.values() for group in g.values() for i in group]
    omitted={m:sorted(set(g)-set(sampler.origin_groups[m])) for m,g in sampler.groups.items()}
    if strict_origin or precursor:print("Temperatures without eligible starts",omitted,flush=True)
    cfg=config(**flags)
    m=WorldModel(cfg).to(device)
    m.calibrate((x.to(device) for x,_ in groups[8]))
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    stages=stages or schedule(horizon)
    plan=[dict(updates=u,batch=b,sampling=k,**timing(16,n)) for n,u,b,k in stages]
    meta=dict(format=FORMAT,time_unit="ps",config=vars(cfg),seed=seed,sources=specs,
              beta=vars(Beta(operator=0)),correlation_weight=.3,plan=plan,
              balanced=balanced,strict_origin=strict_origin,precursor=precursor,
              origin_parents=origins,omitted_temperatures=omitted,
              block_steps=16,loss_all_steps=True,
              total_trajectory_steps=sum(n*u*b for n,u,b,_ in stages),
              **timing(16,horizon))
    (dest/"run.json").write_text(json.dumps(meta,indent=2))
    t0=time.monotonic()
    stage0=0
    update=0
    peak=0.
    if (dest/"resume.pt").is_file():
        last=torch.load(dest/"resume.pt",map_location="cpu",weights_only=True)
        assert meta==last["meta"]
        m.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        sampler.rng.bit_generator.state=last["numpy_rng"]
        torch.set_rng_state(last["cpu_rng"])
        if device=="cuda":torch.cuda.set_rng_state(last["cuda_rng"])
        stage0=last["stage"]
        update=last["updates"]
        peak=last["peak"]
    with (dest/"metrics.jsonl").open("a") as log:
        for index,(n,updates,batch,kind) in enumerate(stages):
            if index<stage0:continue
            sampler.begin_stage(kind,updates*batch)
            def backward(packed,warm):
                x=packed[:,:-1].view(len(packed),16+n,512,2,44)
                stats=objective(m,x,packed[:,-1],16,Beta(operator=0),warm=warm,
                                correlation_weight=.3,checkpoint_steps=16 if n>80 else 0)
                stats[0].backward()
                return stats.detach()
            runner=GraphStep(m,backward,supported=n<=80 and updates>=30)
            for j in range(updates):
                pairs=sampler.indices(batch,n,kind,balanced)
                data=sampler.batch(pairs,n,device)
                rate=(.0015 if index==0 else .0004 if index==1 else .00014)
                rate*=min(1,(update+1)/50)
                opt.param_groups[0]["lr"]=rate
                opt.zero_grad(set_to_none=True)
                stats=runner(data,min(1.,(update+1)/50),n)
                norm=float(clip_gradients(m.parameters()))
                if not torch.isfinite(stats).all() or stats[5]>cfg.bits+.002:
                    raise FloatingPointError(f"Bad objective or rate at {update+1}")
                peak=max(peak,norm)
                opt.step()
                update+=1
                entry=dict(**timing(16,n),stage=index+1,sampling=kind,update=update,
                           batch=batch,elapsed=time.monotonic()-t0,grad=norm,lr=rate,
                           origins=pairs,**dict(zip(METRICS,stats.tolist())))
                print(json.dumps(entry,allow_nan=False),file=log,flush=True)
                if j==0 or (j+1)%25==0 or j+1==updates:
                    print(tag,update,n,round(float(stats[0]),5),round(norm,4),flush=True)
            del runner
            max_trained=max(p[0] for p in stages[:index+1])
            tmp=dest/"stage.tmp"
            torch.save(dict(**meta,model=m.state_dict(),updates=update,trained_steps=max_trained,
                            trained_ps=.1*max_trained,stage=index+1,peak=peak),tmp)
            tmp.replace(dest/"weights.pt")
            stage_path=dest/f"stage-{index+1}.pt"
            if not stage_path.exists():
                stage_path.hardlink_to(dest/"weights.pt")
            torch.save(dict(meta=meta,model=m.state_dict(),optimizer=opt.state_dict(),updates=update,
                            stage=index+1,peak=peak,cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None,
                            numpy_rng=sampler.rng.bit_generator.state),tmp)
            tmp.replace(dest/"resume.pt")
            if n>80 and peak>1e6:
                # Preserve a warning without silently dropping independent controls.
                print("WARNING",tag,"peak pre-clip norm",peak,flush=True)
    assert all(torch.isfinite(q).all() for q in m.parameters())
    ready=dict(tag=tag,updates=update,seed=seed,peak=peak,**timing(16,horizon))
    tmp=dest/"done.tmp"
    tmp.write_text(json.dumps(ready))
    tmp.replace(dest/"done.json")
    return dest/"weights.pt"
