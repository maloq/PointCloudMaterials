"""Independent PTM/TTT evaluation at 8192 atoms. No fitting on this size."""
import json
from pathlib import Path
from collections import deque
import numpy as np
from fibwm.data import read_md
from fibwm import timing
from tools.growth.reference import groups,COLUMNS
from tools.paired_md.phase import Observation


def measure(path):
    md=read_md(path)
    with np.load(path) as a:
        meta=json.loads(str(a["metadata"]))
    n=8192
    assert md["positions"].shape==(1401,n,3) and md["split"]=="test"
    obs=Observation(meta["material"],np.ones(n,np.uint8),component_minimum=2)
    recent=deque(maxlen=5)
    labels=[]
    for q,b in zip(md["positions"][:1177],md["box"][:1177]):
        mass,_=obs(q,b)
        labels.append(groups(obs.components,recent,n))
        assert mass==labels[-1][0]
    y=np.asarray(labels,dtype=np.int16)
    future=y[217:]
    def first(hits):
        return float((hits.argmax()+1)*.1) if hits.any() else None
    stats=dict(parent=meta["seed"],material=meta["material"],T=meta["T"],n=n,
               strict=bool(y[:217,0].max()==0),melt_msd=meta["melt_msd_A2"],
               core30_ps=first(future[4:,6]>=30),
               five_ps=first(np.lib.stride_tricks.sliding_window_view(future[:,0]>=.05*n,5).all(-1)),
               **timing(16,960))
    out=Path("liquid/large")
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/(path.stem+".npz"),labels=y,columns=COLUMNS,ticks=md["timesteps"][:1177])
    (out/(path.stem+".json")).write_text(json.dumps(stats))
    print("SIZE",stats,flush=True)


if __name__=="__main__":
    import sys
    for p in sys.argv[1:]:measure(Path(p))
