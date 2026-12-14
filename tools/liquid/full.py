"""Preregistered liquid_v2 arms. Pilot losses do not select the architecture."""
import json
import sys
import time
import torch
from tools.liquid.curriculum import fit, P
from tools.liquid.evaluate import evaluate

BASE=dict(cap_only=True,lagged_env=True,conditional_prior=True,bits=64)
COMBINED=dict(BASE,products=True,directed=True,physical=True,conserved_atoms=2048,micro_noise=True)


def jobs():
    return [
        ("all96",960,BASE),
        ("combined96",960,COMBINED),
        ("precursor96",960,BASE),
        ("all48",480,BASE),
        ("all24",240,BASE),
        ("all8",80,BASE),
        ("liquid96",960,BASE),
        ("micro96",960,dict(BASE,micro_noise=True)),
        ("geometry96",960,dict(BASE,products=True,directed=True)),
        ("moments96",960,dict(BASE,physical=True,conserved_atoms=2048)),
    ]


def wait(condition,context,hours=48):
    until=time.monotonic()+3600*hours
    while not condition():
        if time.monotonic()>until:raise TimeoutError(context)
        time.sleep(30)


def main(index):
    torch.cuda.set_per_process_memory_fraction(.35)
    seed=(777,137)[index]
    cases=json.loads((P/"cases.json").read_text())
    archive=cases[:154]
    assert len(archive)==154 and all(r["split"]=="train" for r in archive)
    if index==0 and not (P/"connectivity.pt").exists():
        wait(lambda:all((P/"fields"/f"{r['parent']}.json").is_file() for r in archive),"archive")
        from tools.liquid.meter import fit as fit_meter
        fit_meter(archive)
        torch.cuda.empty_cache()
    wait(lambda:(P/"connectivity.pt").exists(),"local meter")
    wait(lambda:(P/"data.json").is_file(),"fresh MD + fields")
    rows=json.loads((P/"data.json").read_text())
    train=[r for r in rows if r["split"]=="train"]
    assert len(train)==270 and len(rows)==406
    if index==0 and not (P/"meter"/"checks.csv").exists():
        from tools.liquid.validate import validate
        validate(rows)
    wait(lambda:(P/"meter"/"checks.csv").exists(),"meter on MD")
    for name,horizon,settings in jobs():
        tag=f"{name}-{seed}"
        print("START",tag,len(train),settings,flush=True)
        path=fit(tag,settings,seed,horizon,train,strict_origin=name=="liquid96",
                 precursor=name=="precursor96")
        torch.cuda.empty_cache()
        for panel,draws in (("valid",16),("legacy",4)):
            evaluate(tag,path,panel=panel,draws=draws,connected=True)
            torch.cuda.empty_cache()
    print("ALL DONE",seed,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
