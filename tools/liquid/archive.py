"""Audit clocks, parent identity and historical test assignments before using a pool."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
from fibwm.data import check_clock
from tools.paired_md.panel import PLAN
from tools.liquid.melts import CASES

ROOT = Path("../../datasets")


def initial(path):
    digest=hashlib.sha256()
    with zipfile.ZipFile(path) as z:
        for key in ("positions_A","velocities_A_ps","box_A"):
            with z.open(key+".npy") as f:
                version=np.lib.format.read_magic(f)
                reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                shape,order,dt=reader(f)
                assert not order and shape[1:]==((3,) if key=="box_A" else (2048,3))
                first=f.read(int(np.prod(shape[1:]))*dt.itemsize)
                digest.update(first)
    return digest.hexdigest()


def inventory():
    rows=[]
    for mat in ("Ni","Al"):
        base=ROOT/("ni_ttt_2048_010ps" if mat=="Ni" else "thermal_ttt_010ps/Al")
        for pool,folder in [("legacy",base)]+[(s,ROOT/("thermal_ttt_"+s+"_010ps")/mat)
                for s in ("within","shape","slow","slopes")]+[("paired",ROOT/"ttt_paired_010ps"/mat)]:
            for path in sorted(folder.glob("*.npz")):
                if path.name=="diagnostics.npz":
                    continue
                with np.load(path) as a:
                    m=json.loads(str(a["metadata"]))
                    dt=m.get("md_step_ps",m.get("dt"))
                    ticks=a["md_step"]
                    check_clock(ticks,dt)
                    np.testing.assert_array_equal(a["atom_id"],np.arange(1,2049))
                    assert len(ticks)>=1177 and ticks[0]==0 and ticks[200]*dt==20
                    assert m.get("sha256",m.get("potential_sha256"))==PLAN[mat][2]
                    temp=m.get("T",m.get("temperature_K"))
                    split=m.get("split","unassigned")
                    if pool=="legacy" and mat=="Ni":
                        split="train" if m["replicate"]<3 else "test"
                    # Legacy shape and slopes were inspected as tests. Keep them out of training.
                    take=split=="train" and pool in ("legacy","within")
                    rows.append(dict(material=mat,pool=pool,T=int(temp),parent=m["seed"],
                        hash=initial(path),split=split,take=take,path=str(path),steps=len(ticks)-1,step_ps=.1))
    by_hash={}
    for r in rows:
        by_hash.setdefault(r["hash"],set()).add(r["parent"])
    blocked={r[k] for r in rows if not r["take"] for k in ("parent","hash")}
    seen=set()
    for r in rows:
        if r["take"]:
            r["take"]=not any(r[k] in blocked or r[k] in seen for k in ("parent","hash"))
            if r["take"]:seen.update([r["parent"],r["hash"]])
    assert not {c[3] for c in CASES}&{r["parent"] for r in rows}
    return rows


if __name__=="__main__":
    from collections import Counter
    rows=inventory()
    for key in sorted({(s["pool"],s["material"]) for s in rows}):
        rr=[s for s in rows if (s["pool"],s["material"])==key]
        print(*key,len(rr),len(set(r["hash"] for r in rr)),Counter(r["split"] for r in rr),
              sum(r["take"] for r in rr),sorted(set(s["T"] for s in rr)),flush=True)
    print("ALL",len(rows),len({r["hash"] for r in rows}),sum(r["take"] for r in rows))
    Path("liquid/archive.json").write_text(json.dumps(rows,indent=2))
