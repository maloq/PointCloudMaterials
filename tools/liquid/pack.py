"""Source-only preprocessing. Cluster measurements travel separately from MD inputs."""
from collections import deque
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from fibwm import timing
from fibwm.data import check_clock, read_md
from fibwm.fields import estimate_r0, grid
from tools.growth.reference import groups, COLUMNS
from tools.liquid.melts import CASES, root, name
from tools.liquid.archive import initial
from tools.liquid.edges import neighbors, stretches, OFFSETS

NEIGHBORS = neighbors()
BITS = 1 << np.arange(len(OFFSETS))

P = Path("liquid")
N=2048
CLOCK=timing(16,960)


def plan():
    rows = json.loads((P/"archive.json").read_text())
    selected = [r for r in rows if r["take"]]
    assert len(selected)==154 and len(set(r["hash"] for r in selected))==154
    for k,(m,t,rep,seed,split) in enumerate(CASES):
        selected.append(dict(material=m,T=t,pool="fresh" if split=="train" else "valid",
                             parent=seed,path=(root(k)/m/(name(m,t,rep)+".npz")).as_posix(),split=split))
    assert len({r["parent"] for r in selected})==406
    for i,r in enumerate(selected):
        r["index"]=i
    return selected


def local_targets(xyz,box,recent):
    # PTM component indices are per-frame. Unambiguous five-frame membership
    # requires a positive ID throughout, equality only within each frame.
    cell=np.floor((xyz.astype(float)%box)*8/box).astype(int)%8
    cell=(cell[:,0]*8+cell[:,1])*8+cell[:,2]
    labels=recent[-1]
    sel=labels>0
    mass=np.bincount(cell[sel],minlength=512)
    # Dominant connected component at a center, filtering zero.
    key,count=np.unique(cell[sel]*2049+labels[sel],return_counts=True)
    order=np.argsort(-count,kind="stable")
    sites,idx=np.unique(key[order]//2049,return_index=True)
    comp=np.zeros(512,dtype=np.int32)
    comp[sites]=key[order[idx]]%2049
    links=((comp[:,None]>0)&(comp[NEIGHBORS]==comp[:,None])) @ BITS
    common=np.zeros(512,dtype=int)
    if len(recent)==5:
        alive=np.all(np.asarray(recent)>0,axis=0)
        common=np.bincount(cell[alive],minlength=512)
    return np.stack((mass,common,links.ravel()),-1).astype(np.int16)


def relabel(r):
    """Only revisit frames used to fit the reader. Preserve old six-link files."""
    from tools.paired_md.phase import Observation
    parent=r["parent"]
    assert r["split"]=="train" and r["pool"] in ("legacy","within")
    path=Path("../liquid_v1/liquid/packets")/f"{parent}.npz"
    ix=stretches(parent)[:,4:]
    obs=Observation(r["material"],np.ones(N,np.uint8),component_minimum=2)
    with np.load(path) as a:
        assert int(a["seed"])==parent and str(a["initial"])==r["hash"]
        check_clock(a["timesteps"],a["md_step_ps"])
        q,b=a["positions"],a["box"]
        old=a["local"][ix]
    masks=[]
    for i in ix.ravel()+1:
        obs(q[i],b[i])
        recent=deque(maxlen=5)
        groups(obs.components,recent)
        masks.append(local_targets(q[i],b[i],recent))
    y=np.stack(masks).reshape(old.shape)
    np.testing.assert_array_equal(y[...,0],old[...,0])
    np.testing.assert_array_equal(y[...,2]&7,old[...,2])
    np.savez_compressed(P/"edges"/f"{parent}.npz",parent=parent,frames=ix,edges=y[...,2])


def produce(r):
    from tools.paired_md.phase import Observation
    parent=r["parent"]
    target=P/"packets"/f"{parent}.npz"
    ready=target.with_suffix(".sha")
    if ready.is_file() and target.is_file():
        return
    path=Path(r["path"])
    md=read_md(path)
    assert md["split"]==r["split"] and md["seed"]==parent
    q,b,t=md["positions"],md["box"],md["timesteps"]
    check_clock(t,md["md_step_ps"])
    assert len(t)>=1177 and t[200]*md["md_step_ps"]==20
    # Recover the cooling history and a 10 ps extension for late-event fate when available.
    stop=min(len(t),1277)
    assert grid(b[216],estimate_r0(q[216],b[216]))[0]==8
    obs=Observation(r["material"],np.ones(N,np.uint8),component_minimum=2)
    recent=deque(maxlen=5)
    labels=[]
    cells=[]
    for i in range(stop):
        mass,_=obs(q[i],b[i])
        record=groups(obs.components,recent)
        assert mass==record[0]
        labels.append(record)
        if 201<=i<1177:
            y=local_targets(q[i],b[i],recent)
            assert y[:,0].sum()==mass and y[:,1].sum()==record[5]
            cells.append(y)
    labels=np.array(labels,dtype=np.int16)
    clear=bool(labels[:217,0].max()==0)
    pre8=bool(labels[:217,6].max()>=8)
    anchor=initial(path)
    assert r.get("hash",anchor)==anchor
    tmp=target.with_suffix(".part.npz")
    np.savez_compressed(tmp,connectivity=26,positions=q[200:1177],box=b[200:1177],timesteps=t[200:1177],
             source=md["source"],seed=parent,split=r["split"],material=r["material"],T=r["T"],
             pool=r["pool"],md_step_ps=md["md_step_ps"],initial=anchor,strict=clear,pre8=pre8,
             local=np.stack(cells),targets=labels,columns=COLUMNS,target_ticks=t[:stop],
             **CLOCK)
    tmp.replace(target)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    ready.with_suffix(".tmp").write_text(digest)
    ready.with_suffix(".tmp").replace(ready)
    print("SAVED",r["pool"],parent,md["source"],clear,pre8,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="plan":
        (P/"edges").mkdir(exist_ok=True)
        (P/"packets").mkdir(exist_ok=True)
        (P/"cases.json").write_text(json.dumps(plan(),indent=2))
    else:
        specs=json.loads((P/"cases.json").read_text())
        for i in range(int(sys.argv[1]),int(sys.argv[2])):
            if i<154: relabel(specs[i])
            else: produce(specs[i])
