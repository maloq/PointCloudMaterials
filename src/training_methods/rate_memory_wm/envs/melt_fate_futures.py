"""Shoot independently thermalized native LJ futures from fixed first-entry configurations."""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .lj3d import LJ3DSwarmConfig, _integrate_verlet_segment
from .melt_replicates import digest
from .order_params import compute_steinhardt_lechner_dellago, largest_cluster_membership


@torch.no_grad()
def sample(root, tag, band, draw, plan, native, anchor):
    c = LJ3DSwarmConfig(**native["generator"])
    streams=plan["forecast"]
    seed=streams["seed_base"]+100*int(tag[-2:])+10*plan["anchors"][band]["band_index"]+draw
    torch.manual_seed(seed)
    source=root/tag/"anchors"/(band+".npz")
    folder=root/"futures"/tag/band/f"draw-{draw:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    full=folder/"history.h5"
    partial=full.with_suffix(".partial.h5")
    final=folder/"complete.json"
    if final.exists():
        rec=load_config(final)
        if rec["anchor_sha256"]!=anchor["sha256"] or digest(full)!=rec["history_sha256"]:
            raise ValueError(f"Existing future changed: {folder}")
        return
    if partial.exists() or full.exists():
        raise ValueError(f"Interrupted future needs its preserved partial receipt: {folder}")
    with np.load(source) as init, h5py.File(partial,"x") as dest:
        atom_id=init["atom_id"]; parents=init["source_cell"]
        present=len(parents)
        total=streams["macros"]+1
        for key in ("atom_id","source_cell","initial_member","frame"):
            dest[key]=init[key]
        dest["step"]=np.arange(total,dtype=np.int64)*c.steps_per_macro
        dest["box_length"]=np.float32(native["box"])
        dest.attrs.update(dt_md=c.dt_md,saved_frames=0,source_shard=tag,band=band,
                          draw=draw,thermostat_seed=seed,anchor_sha256=anchor["sha256"])
        shape=(total,present)
        for key in ("positions","smoothed_positions","w_core","w_pre","q4_bar","q6_bar","component_id","largest_member","n_core_pre"):
            template=init["initial_member" if key=="largest_member" else key]
            dtype=np.float16 if key in ("positions","smoothed_positions") else template.dtype
            tail=template.shape[1:]
            dest.create_dataset(key,shape+tail,dtype=dtype,chunks=(1,1,*tail) if present else None)
        p,v,bar=[torch.from_numpy(init[k]).cuda() for k in ("positions","velocities","smoothed_positions")]
        kw=dict(box_len=native["box"],steps=c.steps_per_macro,dt=c.dt_md,
                t_star=plan["common"]["production_temperature"],gamma=c.gamma_langevin,
                r_cut=c.r_cut,verlet_k=c.verlet_skin_k,rebuild_every=c.verlet_rebuild_every,
                vib_window=c.vib_window_steps)
        maxerr=0.0
        for t in range(total if present else 0):
            if t:
                p,v,_,bar,_,_=_integrate_verlet_segment(p,v,**kw)
                op=compute_steinhardt_lechner_dellago(bar,native["box"])
                mass,members,labels=largest_cluster_membership(op["w_core"],op["w_pre"],op["nbr_idx"],op["dist"])
                if not all(torch.isfinite(x).all() for x in (p,v,mass)):
                    raise FloatingPointError(f"Nonfinite state at {tag}/{band}/{draw}/{t}")
                for key,x in (("n_core_pre",mass),("largest_member",members),("component_id",labels),
                              *((k,op[k]) for k in ("q4_bar","q6_bar","w_core","w_pre"))):
                    dest[key][t]=x.cpu().numpy()
            else:
                for key in ("n_core_pre","largest_member","component_id","q4_bar","q6_bar","w_core","w_pre"):
                    dest[key][0]=init["initial_member" if key=="largest_member" else key]
            for key,x in (("positions",p),("smoothed_positions",bar)):
                arr=x.cpu().numpy(); stored=arr.astype(np.float16)
                maxerr=max(maxerr,float(np.abs(arr-stored.astype(np.float32)).max()))
                dest[key][t]=stored
        dest.attrs.modify("saved_frames",total if present else 0)
        dest.attrs["max_quantization_error_sigma"]=maxerr
    partial.replace(full)
    np.savez(folder/"final_state.npz",positions=p.cpu().numpy(),velocities=v.cpu().numpy(),
             cuda_rng=torch.cuda.get_rng_state().cpu().numpy(),step=streams["macros"]*c.steps_per_macro)
    save_json(final,dict(anchor_sha256=anchor["sha256"],history_sha256=digest(full),
                         source_shard=tag,band=band,seed=seed,draw=draw,
                         source_cell=parents.tolist(),frames=total if present else 0,dt_macro=c.dt_md*c.steps_per_macro,
                         max_quantization_error_sigma=maxerr,gpu=torch.cuda.get_device_name(),job=os.environ.get("SLURM_JOB_ID")))
    print(tag,band,draw,"saved",present,"continuations",flush=True)


def simulate(root,tag,plan):
    native=load_config(root/tag/"recipe.json"); anchors=load_config(root/tag/"anchors/manifest.json")["anchors"]
    for band,info in anchors.items():
        if digest(root/tag/"anchors"/info["file"])!=info["sha256"]:
            raise ValueError(f"Changed fate anchor {tag}/{band}")
        for draw in range(plan["forecast"]["draws"]):
            sample(root,tag,band,draw,plan,native,info)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--shard",required=True)
    a=parser.parse_args()
    cfg=load_config(a.config,resolve_tokens=True)
    simulate(resolve_path(cfg["output"]),a.shard,cfg)
