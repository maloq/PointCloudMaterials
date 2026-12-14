"""Expand just coordinates into continuous fields on H200 CPUs, away from GPU workers."""
import json
from pathlib import Path
import time
import multiprocessing as mp
import numpy as np
from fibwm.data import check_clock, prepare, load
from fibwm import timing

P=Path("liquid")


def expand(row):
    i=row["parent"]
    target=P/"fields"/f"{i}.npz"
    with np.load(P/"packets"/f"{i}.npz") as a:
        assert a["connectivity"]==26
        assert a["split"]==row["split"] and a["seed"]==i and a["T"]==row["T"]
        assert a["material"]==row["material"] and a["pool"]==row["pool"]
        for k,v in timing(16,960).items():assert a[k]==v
        check_clock(a["target_ticks"],a["md_step_ps"])
        np.testing.assert_array_equal(a["target_ticks"][200:1177],a["timesteps"])
        assert a["local"].shape==(976,512,3)
        np.testing.assert_array_equal(a["local"][:,:,0].sum(1),a["targets"][201:1177,0])
        md=dict(positions=a["positions"],box=a["box"],timesteps=a["timesteps"],
                seed=i,source=str(a["source"]),md_step_ps=float(a["md_step_ps"]),split=row["split"])
        assert md["positions"].shape==(977,2048,3)
        report=dict(row,strict=bool(a["strict"]),pre8=bool(a["pre8"]),initial=str(a["initial"]),
                    **timing(16,960))
    if not target.exists():
        tmp=target.with_suffix(".tmp")
        if tmp.exists():
            tmp=target.with_suffix(f".{time.time_ns()}.tmp")
        prepare(md,tmp,history=16,forecast=960)
        x,m,t=load(tmp,training=row["split"]=="train")
        assert m["side"]==8 and x.shape==(1,976,512,2,44)
        np.testing.assert_array_equal(t[0],md["timesteps"])
        tmp.replace(target)
    done=target.with_suffix(".json")
    tmp=done.with_suffix(".pending")
    tmp.write_text(json.dumps(report))
    tmp.replace(done)
    print("READY",i,row["pool"],report["strict"],flush=True)


def watch():
    cases=json.loads((P/"cases.json").read_text())
    # Reuse completed v1 files read-only, without admitting v2 files to v1.
    old=Path("../liquid_v1/liquid")
    assert cases[:234]==json.loads((old/"cases.json").read_text())
    assert len({r["parent"] for r in cases})==len(cases)==406
    for row in cases[:234]:
        for sub,ext in (("fields","npz"),("fields","json"),("packets","npz"),("packets","sha")):
            path=P/sub/f"{row['parent']}.{ext}"
            path.parent.mkdir(exist_ok=True)
            source=(old/sub/path.name).absolute()
            if not path.is_symlink():path.symlink_to(source)
            assert path.resolve()==source.resolve()
    known={r["hash"] for r in json.loads((P/"archive.json").read_text())}
    folder=P/"fields"
    folder.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(5) as pool:
        deadline=time.time()+2*86400
        while time.time()<deadline:
            done={int(f.stem) for f in folder.glob("*.json") if f.is_file()}
            if len(done)==len(cases):
                results=[json.loads((folder/f"{r['parent']}.json").read_text()) for r in cases]
                assert len({r["initial"] for r in results})==len(cases)==406
                assert not known&{r["initial"] for r in results if r["pool"] in ("fresh","valid")}
                assert sum(r["split"]=="train" for r in results)==270
                tmp=P/"data.tmp"
                tmp.write_text(json.dumps(results,indent=2))
                tmp.replace(P/"data.json")
                print("DONE",len(results),flush=True)
                return
            todo=[r for r in cases[234:] if r["parent"] not in done and (P/"packets"/f"{r['parent']}.sha").exists()]
            if todo:pool.map(expand,todo[:20],chunksize=1)
            else:time.sleep(20)
        raise TimeoutError("Missing data")


if __name__=="__main__":
    watch()
