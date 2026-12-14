"""A matched TTT grid for independent GPU melts, with no training reuse."""
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import multiprocessing as mp
import shutil
import time
import numpy as np
from fibwm import timing
from fibwm.data import read_md
from tools.liquid.melts import CASES, COLD_ROOT, LARGE_ROOT, large_cases, name
from tools.paired_md.panel import PLAN

GRID = {
    "Ni": (125,150,200,250,300,350,400,450,500,550,600,650,700,750,800,825,850,
           875,900,925,950,975,1000,1050,1100,1150,1200,1250,1300,1350,1400),
    "Al": (120,160,200,240,260,280,300,310,320,330,340,360,380,400,425,450,475,
           500,520,550,575,600,650,700,750,800,850,900,950,1000),
}
OUT=Path("liquid/dense")
RAW=Path("../../datasets/liquid_dense_010ps")
EVENTS=("core8","core30","largest30","p1","p5","p10","p20","p50")


def plan():
    reserved=defaultdict(list)
    for m,t,r,s,split in CASES[80:]:
        if split=="test":reserved[m,t,2048].append((r,s,COLD_ROOT))
    for m,t,r,s,split,n in large_cases():
        reserved[m,t,n].append((r,s,LARGE_ROOT))
    # Sample the entire temperature range early. Assignment precedes observations.
    rng=np.random.default_rng(20261215)
    cells=[(m,t) for m in GRID for t in GRID[m]]
    rows=[]
    for j in range(8):
        for k in rng.permutation(len(cells)).tolist():
            m,t=cells[k]
            for n in (2048,8192):
                previous=reserved[m,t,n]
                if j<len(previous):
                    rep,seed,folder=previous[j]
                else:
                    rep,seed,folder=510+j,743120001+131*len(rows),RAW
                tag=name(m,t,rep) if n==2048 else f"{m}8192-T{t}-melt{rep}"
                rows.append(dict(material=m,T=t,n=n,rep=rep,parent=seed,split="test",
                                 path=(folder/m/(tag+".npz")).as_posix(),reuse=folder!=RAW))
    assert len({r["path"] for r in rows})==len({r["parent"] for r in rows})==len(rows)==976
    assert not {r["parent"] for r in rows}&{s for _,_,_,s,split in CASES if split=="train"}
    return rows


def events(y,n):
    assert y.shape==(960,7)
    def first(h):
        return round((int(h.argmax())+1)*.1,1) if h.any() else None
    def sustained(h):
        return first(np.lib.stride_tricks.sliding_window_view(h,5).all(-1))
    # core5 already contains five-frame common-atom membership.
    out={f"core{k}":first(y[4:,6]>=k) for k in (8,30)}
    out["largest30"]=sustained(y[:,4]>=30)
    for pct in (1,5,10,20,50):
        out[f"p{pct}"]=sustained(y[:,0]*100.0>=pct*n)
    return out


def measure(row):
    from tools.paired_md.phase import Observation
    from tools.growth.reference import groups,COLUMNS
    path=Path(row["path"])
    m,n,s=row["material"],row["n"],row["parent"]
    md=read_md(path)
    with np.load(path) as a:
        meta=json.loads(str(a["metadata"]))
        assert meta["T"]==row["T"] and meta["sha256"]==PLAN[m][2]
        assert meta["backend"]=="pcm_cuda_graph_fp32" and meta["hold_ps"]==120
        initial=hashlib.sha256(b"".join(a[k][0].tobytes() for k in
                                 ("positions_A","velocities_A_ps","box_A"))).hexdigest()
    assert md["seed"]==s and md["split"]=="test" and md["positions"].shape==(1401,n,3)
    np.testing.assert_array_equal(md["timesteps"],np.arange(1401)*100)
    if row["reuse"]:
        ref=(Path("liquid/large")/(path.stem+".npz") if n==8192 else Path("liquid/packets")/f"{s}.npz")
        with np.load(ref) as a:
            key,ticks=("labels","ticks") if n==8192 else ("targets","target_ticks")
            np.testing.assert_array_equal(a[ticks][:1177],md["timesteps"][:1177])
            assert tuple(a["columns"])==COLUMNS
            y=a[key][:1177]
    else:
        obs=Observation(m,np.ones(n,np.uint8),component_minimum=2)
        recent=deque(maxlen=5)
        y=np.empty((1177,len(COLUMNS)),np.int16)
        for i in range(len(y)):
            mass,_=obs(md["positions"][i],md["box"][i])
            y[i]=groups(obs.components,recent,n)
            assert mass==y[i,0]
    stats=dict(**row,**timing(16,960),initial=initial,strict=bool(y[:217,0].max()==0),
               pre8=bool(y[:217,6].max()>=8),**events(y[217:],n))
    np.savez_compressed(OUT/f"{s}.npz",targets=y,ticks=md["timesteps"][:1177],columns=COLUMNS)
    tmp=OUT/f"{s}.tmp"
    tmp.write_text(json.dumps(stats))
    tmp.replace(OUT/f"{s}.json")
    return stats


def summarize(results):
    assert len({r["initial"] for r in results})==len(results)
    points=defaultdict(list)
    for row in results:
        points[row["material"],row["n"],row["T"]].append(row)
    path=OUT/"points.tmp"
    with path.open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["material","atoms","T","parents","event","hits","mean_ps","se_ps","censor_ps"])
        for (m,n,t),rows in sorted(points.items()):
            assert len(rows)<=8
            for event in EVENTS:
                x=[r[event] for r in rows]
                y=[v if v is not None else 95.6 for v in x]
                se=float(np.std(y,ddof=1)/np.sqrt(len(y))) if len(y)>1 else ""
                writer.writerow([m,n,t,len(x),event,sum(v is not None for v in x),np.mean(y),se,95.6])
    path.replace(OUT/"points.csv")


def run():
    from tools.liquid.work_gpu import generate
    OUT.mkdir(exist_ok=True,parents=True)
    rows=plan()
    (OUT/"manifest.json").write_text(json.dumps(rows,indent=2))
    results=[json.loads((OUT/f"{r['parent']}.json").read_text()) for r in rows
             if (OUT/f"{r['parent']}.json").is_file()]
    known={r["parent"] for r in results}
    remaining=deque(r for r in rows if not r["reuse"] and r["parent"] not in known)
    reuse={r["parent"]:r for r in rows if r["reuse"] and r["parent"] not in known}
    active={}
    deadline=time.monotonic()+36*3600
    with ProcessPoolExecutor(5,mp_context=mp.get_context("spawn")) as workers:
        while active or remaining or reuse:
            if time.monotonic()>deadline:raise TimeoutError("Missing melts")
            for future in list(active):
                if future.done():
                    results.append(future.result())
                    del active[future]
                    print("MEASURED",len(results),flush=True)
                    summarize(results)
            for s,r in list(reuse.items()):
                if len(active)>=8:break
                ready=(Path("liquid/large")/(Path(r["path"]).stem+".json") if r["n"]==8192
                       else Path("liquid/packets")/f"{s}.sha")
                if ready.exists():
                    active[workers.submit(measure,r)]=s
                    del reuse[s]
            if remaining and len(active)<10:
                if shutil.disk_usage(".").free<15_000_000_000:
                    raise RuntimeError("Low disk space")
                r=remaining.popleft()
                generate(r["material"],r["T"],r["rep"],r["parent"],"test",r["n"],destination=RAW)
                active[workers.submit(measure,r)]=r["parent"]
            else:time.sleep(3)
    assert len(results)==976
    summarize(results)
    print("COMPLETE",len(results),flush=True)


if __name__=="__main__":run()
