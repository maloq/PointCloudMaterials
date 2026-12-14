"""Passive local mass, five-frame survival and periodic connectivity readout."""
import json
from pathlib import Path
import numpy as np
from numba import njit
import torch
from torch import nn
from torch.nn import functional as F
from fibwm import timing
from fibwm.data import load
from fibwm.geometry import geometry
from tools.growth.readout import descriptors

P=Path("liquid")
from tools.liquid.edges import neighbors, stretches, OFFSETS, device_neighbors, roots


def _side(n):
    side = round(n ** (1/3))
    if side**3 != n:
        raise ValueError("Expected a cubic grid")
    return side


class Meter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(22))
        self.register_buffer("scale",torch.ones(22))
        self.node=nn.Sequential(nn.Linear(22,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.mass=nn.Linear(16,3)
        self.edge=nn.Sequential(nn.Linear(33,16),nn.SiLU(),nn.Linear(16,1))

    @property
    def nbr(self):
        """Legacy eight-cube table for callers that inspect the original meter."""
        return device_neighbors(8, self.center.device)

    def forward(self,features):
        h=self.node(((features[...,:22]-self.center)/self.scale).clamp(-8,8))
        occupancy,count,survive=self.mass(h).unbind(-1)
        nbr=device_neighbors(_side(h.size(-2)), h.device)
        a,b=h.unsqueeze(-2),h[...,nbr,:]
        pair=torch.cat((a+b,(a-b).abs(),features[...,22:,None]),-1)
        return occupancy, 1+F.softplus(count), survive, self.edge(pair).squeeze(-1)

    def inputs(self,x,geo,*,features=None):
        f=descriptors(x,geo) if features is None else features
        u=F.normalize(x[:,4:,:,0,28:41],dim=-1,eps=1e-6)
        nbr=device_neighbors(geo.side, x.device)
        pair=(u.unsqueeze(-2)*u[:,:,nbr]).sum(-1)
        return torch.cat((f,pair),-1)

    def observe(self,x,geo):
        return self.observe_features(self.inputs(x,geo))

    def observe_features(self,features):
        active,size,shared,edges=self(features)
        mass=active.sigmoid()*size
        return mass,torch.cat((mass[...,None],(mass*shared.sigmoid())[...,None],
                               (active>=0)[...,None],edges>=0),-1)


def loss(model, features, labels):
    active,size,shared,edges=model(features)
    count,alive,links=labels.unbind(-1)
    occupied=(count>0).float()
    bits=torch.arange(len(OFFSETS),device=links.device)
    link=((links.long().unsqueeze(-1)>>bits)&1).float()
    valid=occupied.unsqueeze(-1)*occupied[...,device_neighbors(_side(count.size(-1)), count.device)]
    return (F.binary_cross_entropy_with_logits(active,occupied)
            + (F.smooth_l1_loss(size,count,reduction="none")*occupied).mean()
            + (F.binary_cross_entropy_with_logits(shared,alive/count.clamp_min(1),reduction="none")*occupied).mean()
            + (F.binary_cross_entropy_with_logits(edges,link,reduction="none")*valid).mean())


@njit(cache=True)
def components(local,nbr):
    """Union occupied cells connected by predicted links, including wrapped edges."""
    assert local.shape[1]==len(nbr) and local.shape[2]==3+nbr.shape[1]
    result=np.zeros((len(local),5),np.float32)
    for k in range(len(local)):
        x=local[k]
        p=np.arange(len(x))
        for i in range(len(x)):
            if x[i,2]<.5:continue
            for j in range(nbr.shape[1]):
                b=nbr[i,j]
                if x[i,3+j]<.5 or x[b,2]<.5:continue
                a=i
                while p[a]!=a:a=p[a]
                while p[b]!=b:b=p[b]
                if b!=a:p[max(a,b)]=min(a,b)
        m=np.zeros(len(x))
        c=np.zeros(len(x))
        peak=np.zeros(len(x))
        index=np.zeros(len(x))
        for i in range(len(x)):
            result[k,0]+=x[i,0]
            if x[i,2]<.5:continue
            a=i
            while p[a]!=a:a=p[a]
            m[a]+=x[i,0]
            c[a]+=x[i,1]
            if x[i,0]>peak[a]:
                peak[a]=x[i,0]
                index[a]=i
        result[k,1]=m.max()
        result[k,2]=c.max()
        result[k,3]=index[m.argmax()] if m.max()>0 else -1
        result[k,4]=index[c.argmax()] if c.max()>0 else -1
    return result


def _component_stats(x, nbr):
    batch, n, _ = x.shape
    active = x[..., 2] >= .5
    valid = active[..., None] & active[:, nbr] & (x[..., 3:] >= .5)
    k, i, edge = valid.nonzero(as_tuple=True)
    root = roots(batch*n, k*n+i, k*n+nbr[i, edge]).view(batch, n) % n
    mass, alive = (v.double().masked_fill(~active, 0) for v in x[..., :2].unbind(-1))
    peak = torch.zeros_like(mass).scatter_reduce_(1, root, mass, reduce="amax")
    ids = torch.arange(n, device=x.device).expand_as(root)
    first = torch.where((mass > 0) & (mass == peak.gather(1, root)), ids, n)
    index = torch.full_like(root, n).scatter_reduce_(1, root, first, reduce="amin") % n

    def largest(values):
        sums = torch.zeros_like(values).scatter_add_(1, root, values)
        size, winner = sums.max(1)
        site = index.gather(1, winner[:, None]).squeeze(1)
        return size, torch.where(size > 0, site, -1)

    m, im = largest(mass)
    c, ic = largest(alive)
    return torch.stack((m, c, im, ic), -1).float()


@torch.no_grad()
def components_gpu(local_tensor, side=None):
    """[...,sites,16] -> [...,5], with the same tie breaks and rounding as components."""
    n = local_tensor.size(-2)
    if side is None:
        side = _side(n)
    if local_tensor.shape[-2:] != (side**3, 3+len(OFFSETS)):
        raise ValueError("Inconsistent local graph")
    x = local_tensor.reshape(-1, n, 3+len(OFFSETS))
    nbr = device_neighbors(side, x.device)
    # The legacy total includes inactive sites and rounds after each FP32 add.
    # Accumulate in site order over the whole batch to preserve onset thresholds.
    total = x.new_zeros(len(x), dtype=torch.float32)
    for column in x[..., 0].unbind(1):
        total.add_(column)
    stats = torch.cat([_component_stats(part, nbr) for part in x.split(max(1, 262144//n))])
    return torch.cat((total[:, None], stats), -1).reshape(*local_tensor.shape[:-2], 5)


def fit(rows,device="cuda",updates=1600):
    # Frozen before scoring. The development and original test melts stay out.
    train=[r for r in rows if r["split"]=="train" and r["pool"] in ("legacy","within")]
    assert len(set(r["parent"] for r in train))==len(train)==154
    torch.manual_seed(42113)
    model=Meter().to(device)
    bank=[]
    for r in train:
        parent=r["parent"]
        x,meta,ticks=load(P/"fields"/f"{parent}.npz",training=True)
        assert meta["seed"]==parent
        with np.load(P/"packets"/f"{parent}.npz") as a:
            np.testing.assert_array_equal(a["timesteps"],ticks[0])
            assert a["split"]=="train"
            # One randomly placed 8-frame stretch in each eighth of the trajectory.
            ix=stretches(parent)
            signal=torch.tensor(x[0][ix],device=device,dtype=torch.float32)
            labels=a["local"][ix[:,4:]]
            with np.load(P/"edges"/f"{parent}.npz") as extra:
                assert extra["parent"]==parent
                np.testing.assert_array_equal(extra["frames"],ix[:,4:])
                np.testing.assert_array_equal(extra["edges"]&7,labels[...,2])
                labels[...,2]=extra["edges"]
            target=torch.tensor(labels,device=device,dtype=torch.float32)
        geo=geometry(8,signal.new_full((8,),meta["pitch_r0"]),3.6,2.8,.75)
        with torch.no_grad():
            bank.append(torch.cat((model.inputs(signal,geo),target),-1).flatten(0,1))
    data=torch.cat(bank)
    del bank
    std,mean=torch.std_mean(data[...,:22],dim=(0,1))
    model.center.copy_(mean)
    model.scale.copy_(std.clamp_min(1e-4))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for k in range(updates):
        batch=data[torch.randint(len(data),(24,),device=device)]
        score=loss(model,batch[...,:-3],batch[...,-3:])
        opt.zero_grad(set_to_none=True)
        score.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if k%100==0:print("meter",k,score.item(),flush=True)
    tmp=P/"connectivity.tmp"
    torch.save(dict(model=model.state_dict(),parents=[r["parent"] for r in train],
                    **timing(16,960),connectivity=26,context_fields=5,updates=updates),tmp)
    tmp.replace(P/"connectivity.pt")


def restore(device):
    ck=torch.load(P/"connectivity.pt",map_location=device,weights_only=True)
    assert ck["step_ps"]==.1 and ck["context_fields"]==5 and ck["connectivity"]==26
    meter=Meter().to(device)
    meter.load_state_dict(ck["model"])
    return meter.eval().requires_grad_(False)


if __name__=="__main__":
    torch.cuda.set_per_process_memory_fraction(.25)
    fit(json.loads((P/"cases.json").read_text()))
