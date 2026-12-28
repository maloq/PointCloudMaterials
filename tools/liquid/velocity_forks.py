"""Train-only FastEAM pilot. Voxel permutations conserve the hard-cell momentum and covariance."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from fibwm import data, gpu_fields, STEP_PS, timing
from tools.liquid.velocity_pack import campaign, read, HISTORY
from tools.md.fast_eam_gpu import FastEAMBatchedGPU, MODE_NPT_ISO, POTENTIALS
from tools.md.generate import MATERIALS

GROUPS = ("same", "local", "global")
LAGS = (1, 16, 80)


def branches(x, v, box, side, draws, rng):
    """Three ensembles at common coordinates. Reassign entire Cartesian velocity vectors."""
    cell = np.floor((x % box)/box*side).astype(int) % side
    bins = np.ravel_multi_index(cell.T, (side,)*3)
    order = np.argsort(bins, kind="stable")
    local = np.empty((draws, *v.shape), dtype=float)
    for k in range(draws):
        local[k, order] = v[np.lexsort((rng.random(len(x)), bins))]
    glob = np.stack([rng.permutation(v) for _ in range(draws)])
    same = np.broadcast_to(v, local.shape)
    out = np.concatenate((same, local, glob))
    np.testing.assert_allclose(out.sum(1), np.broadcast_to(v.sum(0), (len(out), 3)), atol=1e-8)
    np.testing.assert_allclose((out**2).sum((1,2)), (v**2).sum(), rtol=1e-10)
    return out


def train_state(root, record):
    if record["split"] != "train":
        raise ValueError("MD forks require a training parent")
    with np.load(root/record["path"]) as raw:
        meta=json.loads(str(raw["metadata"]))
        if meta["potential_sha256"] != POTENTIALS[record["material"]][1]:
            raise ValueError("Potential differs from the parent trajectory")
    row, md, vel, _ = read(root,record)
    pos, box, v = [np.asarray(a[HISTORY],dtype=float) for a in (md["positions"],md["box"],vel)]
    return row, pos, box, v


def pilot(root, record, draws):
    row, q, box, v = train_state(root, record)
    mat = row["material"]
    seed = row["parent"]
    velocities=branches(q,v,box,8,draws,np.random.default_rng(seed+11))
    r0 = gpu_fields.estimate_r0(q,box,device="cuda")
    dt = .001
    stride = round(STEP_PS/dt)
    saved=[0]
    snapshots={}
    start=time.monotonic()
    with FastEAMBatchedGPU(mat,len(q),batches=len(velocities),seed=seed+13) as md:
        md.set_state(q,velocities,box)
        reported=md.get_state()
        np.testing.assert_allclose(reported["v"], velocities, rtol=1e-5,atol=1e-4)
        ready=time.monotonic()
        for step in range(1,max(LAGS)+1):
            md.step_block(stride,mode=MODE_NPT_ISO,dt=dt,temp_start=row["T"],
                          tau_t=.1,tau_p=1.,compressibility=MATERIALS[mat]["beta"])
            reported=md.get_state()
            if not all(np.isfinite(reported[k]).all() for k in ("v","q","box","pe","temp")):
                raise FloatingPointError(seed)
            saved.append(saved[-1]+stride)
            if step in LAGS:
                snapshots[step] = (reported,time.monotonic()-ready)
    data.check_clock(np.array(saved),dt)
    rows=[]
    for step,(st,elapsed) in snapshots.items():
        b=torch.as_tensor(st["box"],dtype=torch.double,device="cuda")
        x=torch.as_tensor(st["q"],dtype=torch.double,device="cuda")
        origin=torch.as_tensor(q/box,dtype=torch.double,device="cuda")[None]*b[:,None]
        # Q6 is purely positional. Net displacement is measured separately from the branch point.
        q6=gpu_fields._project(x,origin,b,r0,8)[:,:,0,28:41]
        d=gpu_fields.minimum_image(x-origin,b[:,None])
        d=d-d.mean(1,keepdim=True)
        for k,name in enumerate(GROUPS):
            s=slice(k*draws,(k+1)*draws)
            def spread(z):
                return z[s].var(0,unbiased=True).mean().item()
            rows.append(dict(parent=seed,material=mat,T=row["T"],cooling_ps=row["cooling_ps"],
                ensemble=name,draws=draws,split="train",**timing(HISTORY,step),
                init_seconds=ready-start,md_and_download_seconds=elapsed,dx_var=spread(d),
                q6_var=spread(q6),q6_norm_var=spread(q6.norm(dim=-1)),
                avg_t=st["temp"][s].mean(),pe_atom=st["pe"][s].mean()/len(q)))
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,default=Path("../liquid_v3_md"))
    cli.add_argument("--draws",type=int,default=8)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    if args.draws<2:
        raise ValueError("Need at least two continuations")
    all_rows=[]
    for cooling,choices in [(20, [("Al",330),("Ni",900)]),(2,[("Al",320),("Ni",850)])]:
        pool=campaign(args.root,cooling)
        for material,temp in choices:
            parents=[r for r in pool if r["split"]=="train" and r["material"]==material and r["T"]==temp][:2]
            if len(parents)!=2:
                raise ValueError("Missing pilot parents")
            for r in parents:
                results=pilot(args.root,r,args.draws)
                print("train",r["parent"],material,temp,results[-1],flush=True)
                all_rows.extend(results)
                pd.DataFrame(all_rows).to_csv(args.out,index=False)
    print("FORK_PILOT_OK",flush=True)
