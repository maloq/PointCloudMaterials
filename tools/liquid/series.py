"""Historical liquid_v1 pilot selection. The v2 full queue is independent."""
from pathlib import Path
import json
import sys
import statistics
import time
import torch
from tools.liquid.pilot import ARMS, config, pilot, P

SEEDS = (777,137)
B = {"lags":{"lagged_env":True},"prior":{"conditional_prior":True},
     "both":{"lagged_env":True,"conditional_prior":True}}
CD = {"gaunt":{"products":True}, "direction":{"directed":True},
      "moments":{"physical":True},"micro":{"micro_noise":True}}


def result(arm,seed):
    return P/"pilots"/f"{arm}-{seed}"/"ready.json"


def wait_all(arms):
    deadline=time.time()+6*3600
    while time.time()<deadline:
        if all(result(a,k).is_file() for k in SEEDS for a in arms):return
        time.sleep(20)
    raise RuntimeError(f"Unfinished pilot: {arms}")


def select(arms,stage):
    wait_all(arms)
    scores={}
    for arm in arms:
        runs=[]
        for seed in SEEDS:
            meta=json.loads(result(arm,seed).read_text())
            log=Path(meta["checkpoint"]).with_name("metrics.jsonl")
            rows=[json.loads(line) for line in log.read_text().splitlines()]
            # Same updates on both seeds. Spike logging must not change this sample.
            tail=[r for r in rows if r["update"]>1588 and r["update"]%10==0]
            runs.append(dict(seed=seed,peak_logged=meta["peak"],tail_loss=statistics.mean(r["loss"] for r in tail),
                             price=statistics.mean(r["op_bpc_step"] for r in tail)))
        scores[arm]=dict(runs=runs,score=statistics.mean(r["tail_loss"] for r in runs),
                         stable=all(r["peak_logged"]<=1000 for r in runs))
    valid=[a for a in arms if scores[a]["stable"]]
    if not valid:raise RuntimeError("No stable pilot: "+str(scores))
    chosen=min(valid,key=lambda a:scores[a]["score"])
    report=dict(stage=stage,choice=chosen,details=scores)
    path=P/f"selection-{stage}.json"
    tmp=path.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(path)
    print("CHOICE",stage,chosen,flush=True)
    return chosen


def spec(arm):
    if arm in ARMS:return ARMS[arm]
    if arm in B:
        prev=json.loads((P/"selection-A.json").read_text())["choice"]
        return {**spec(prev),**B[arm]}
    if arm in CD:
        prev=json.loads((P/"selection-B.json").read_text())["choice"]
        return {**spec(prev),**CD[arm]}
    raise KeyError(arm)


def run(stage,slot):
    if stage=="B":
        select(("cap","white"),"A")
        names=list(B)
    elif stage=="CD":
        best=json.loads((P/"selection-A.json").read_text())["choice"]
        select((best,*B),"B")
        names=list(CD)
    else:
        raise ValueError(stage)
    torch.cuda.set_per_process_memory_fraction(.35)
    for i,arm in enumerate(names):
        seed=SEEDS[(i+slot)%2]
        pilot(f"{arm}-{seed}",config(**spec(arm)),seed)
        torch.cuda.empty_cache()


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
