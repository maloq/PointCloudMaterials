"""Consume only atomically published MD files."""
import concurrent.futures as cf
import time
from pathlib import Path
import json
from tools.liquid.pack import produce
from tools.liquid.size_check import measure

def watch():
    cases=json.loads(Path("liquid/cases.json").read_text())[234:]
    pending={Path(r["path"]):r for r in cases
             if not Path(f"liquid/packets/{r['parent']}.sha").exists()}
    done={p.stem for p in Path("liquid/large").glob("*.json")}
    active={}
    deadline=time.time()+24*3600
    with cf.ProcessPoolExecutor(5) as pool:
        while pending or len(done)<48 or active:
            if time.time()>deadline:raise TimeoutError("Missing GPU trajectories")
            for path,r in list(pending.items()):
                if path.exists():
                    active[pool.submit(produce,r)]=path
                    del pending[path]
            for path in Path("../../datasets/liquid_8192_010ps").glob("*/*.npz"):
                if path.stem not in done:
                    active[pool.submit(measure,path)]=path
                    done.add(path.stem)
            for future,path in list(active.items()):
                if future.done():
                    future.result()
                    del active[future]
            time.sleep(3)
    print("COMPLETE",len(cases),len(done),flush=True)

if __name__=="__main__": watch()
