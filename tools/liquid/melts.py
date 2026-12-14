"""Independent liquid_v1 and v2 melts. Fixed parent splits before measuring any event."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from fibwm import timing
from fibwm.data import check_clock
from tools.paired_md.panel import PLAN, name

ROOT = Path("../../datasets/liquid_v1_010ps")
TEMPERATURES = {"Ni": (850, 1000, 1050, 1100, 1150, 1200), "Al": (360, 450, 520, 600)}
HOLD = 120
POINTS = [(m,t) for m in TEMPERATURES for t in TEMPERATURES[m]]


def cases():
    rng = np.random.default_rng(20261213)
    for k,(m,t) in enumerate(POINTS):
        valid = set(rng.choice(8,2,replace=False))
        for j in range(8):
            yield m,t,410+j,713120001 + 131*(8*k+j),("test" if j in valid else "train")


COLD = {"Ni": (150,250,350,450), "Al": (240,280,320)}
COLD_ROOT = Path("../../datasets/liquid_v2_010ps")
ORIGINAL = list(cases())


def extension():
    # Keep every v1 split fixed. Preassign eight test parents at every temperature.
    rng = np.random.default_rng(20261214)
    points = [(m,t) for m in COLD for t in COLD[m]]
    k = 0
    for m,t in points + POINTS:
        new = (m,t) in points
        for j in rng.permutation(16 if new else 6).tolist():
            yield m,t,430+j,723120001+131*k,("train" if new and j<8 else "test")
            k += 1


CASES = ORIGINAL + list(extension())
LARGE_ROOT = Path("../../datasets/liquid_8192_010ps")


def large_cases():
    points=[("Ni",850),("Al",320),("Ni",250),("Al",240),("Ni",1150),("Al",600)]
    for j in range(8):
        for k,(m,t) in enumerate(points):
            yield m,t,490+j,733120001+131*(6*j+k),"test",8192


def root(index):
    return ROOT if index < len(ORIGINAL) else COLD_ROOT


def simulate(index):
    mat,temp,rep,seed,split = CASES[index]
    folder = root(index) / mat
    folder.mkdir(parents=True,exist_ok=True)
    job = dict(condition=(temp,0,rep),seed=seed,hold_ps=HOLD,folder=folder,split=split)
    if mat=="Ni":
        from tools.paired_md.simulate import simulate as ni
        ni(folder,index,campaign=job)
    else:
        from tools.paired_md.sim import run
        run(mat,index,campaign=job)
    path=folder/(name(mat,temp,rep)+".npz")
    with np.load(path) as a:
        m=json.loads(str(a["metadata"]))
        assert (m["seed"],m["split"],m.get("T",m.get("temperature_K")),m["hold_ps"])==(seed,split,temp,HOLD)
        assert m.get("sha256",m.get("potential_sha256"))==PLAN[mat][2]
        check_clock(a["md_step"],m.get("md_step_ps",m.get("dt")))
        np.testing.assert_array_equal(a["md_step"],np.arange(1401)*100)
        np.testing.assert_array_equal(a["atom_id"],np.arange(1,2049))
        x,v,b=a["positions_A"],a["velocities_A_ps"],a["box_A"]
        assert x.shape==v.shape==(1401,2048,3) and b.shape==(1401,3)
        assert all(np.isfinite(y).all() for y in (x,v,b)) and (b>0).all()
        digest=hashlib.sha256(b"".join(y[0].tobytes() for y in (x,v,b))).hexdigest()
    print("verified",index,seed,digest,flush=True)
    return dict(parent=seed,source=path.stem,material=mat,T=temp,split=split,initial_sha256=digest,
                cooling_ps=20,hold_ps=HOLD,hold_index=200,forecast_origin=216,**timing(16,960))


if __name__=="__main__":
    if sys.argv[1]=="verify":
        rows=[simulate(i) for i in range(len(CASES))]
        assert len({r["initial_sha256"] for r in rows})==len({r["parent"] for r in rows})==252
        assert sum(r["split"]=="train" for r in rows)==116
        (COLD_ROOT/"manifest.json").write_text(json.dumps(rows,indent=2))
    else:
        simulate(int(sys.argv[1]))
