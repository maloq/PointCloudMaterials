"""Exercise the actual production I/O, gradient, checkpoint and both readers before submission."""
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from fibwm import timing
from fibwm.train import restore
from tools.liquid import local_70_30 as run, velocity_pack as pack


def smoke(root, dest):
    for folder in ["fields", "labels", "labels_ptm"]:
        (dest/folder).mkdir()
    rows=[]
    records=pack.campaign(root,20)
    for material,temp in (("Al",330),("Ni",900)):
        for split in ("train","test"):
            tick=time.monotonic()
            r=next(r for r in records if r["material"]==material and r["T"]==temp and r["split"]==split)
            bundle=pack.read(root,r)
            rows.append(pack.prepare_one(dest,bundle,"cuda"))
            print("OK",split,material,r["parent"],time.monotonic()-tick,flush=True)
    (dest/"manifest.json").write_text(json.dumps(dict(rows=rows,**timing(16,960))))
    assert run.split_parents(rows)==rows
    for arm in ("v42_full","v42_shift"):
        weights=run.train(dest,arm=arm,updates=1,batch=1,reader_updates=2,device="cuda",curriculum=False)
        model,ck=restore(weights,"cpu")
        assert all(w.abs().sum()>0 for w in model.velocity_lift.mix.values())
        print(arm,ck["step_ps"],ck["trained_steps"],"peak GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
        if arm=="v42_full":
            run.evaluate(dest,arm=arm,draws=2,device="cuda",labels="both")
            for folder in [dest,dest/"ptm"]:
                a=pd.read_csv(folder/"parents.csv")
                assert a.parent.nunique()==2 and np.isfinite(a.mean_site_step_bits).all()
                assert (folder/"eval/audit_summary.json").is_file()
                print("Verified",folder,len(a),flush=True)
    print("END_TO_END_OK",flush=True)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="v42-smoke-") as work:
        smoke(Path("../liquid_v3_md").resolve(),Path(work))
