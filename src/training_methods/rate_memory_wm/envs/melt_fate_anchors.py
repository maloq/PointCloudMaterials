"""Recover exact first-entry phase-space anchors for a prospectively declared spontaneous-LJ fate assay."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .lj3d import LJ3DSwarmConfig, _integrate_verlet_segment
from .melt_replicates import digest


@torch.no_grad()
def capture(root, tag):
    source = root / tag
    folder = source / "anchors"
    folder.mkdir(exist_ok=True)
    plan = load_config(root / "plan.json")
    recipe = load_config(source / "recipe.json")
    cfg = LJ3DSwarmConfig(**recipe["generator"])
    receipt = load_config(source / "launch-replay.json")
    with np.load(source / "launch_state.npz") as launch:
        p,v,bar = [torch.from_numpy(launch[k]).cuda() for k in ("positions","velocities","smoothed_positions")]
        torch.cuda.set_rng_state(torch.from_numpy(launch["cuda_rng"]))
        atom_id = launch["atom_id"]
    args = dict(box_len=recipe["box"], steps=cfg.steps_per_macro, dt=cfg.dt_md,
                t_star=plan["common"]["production_temperature"], gamma=cfg.gamma_langevin,
                r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k, rebuild_every=cfg.verlet_rebuild_every,
                vib_window=cfg.vib_window_steps)
    with h5py.File(source / "history.h5") as f:
        n = f.attrs["saved_frames"]
        masses = f["n_core_pre"][:n,:,0]
        records = {}
        for name,band in plan["anchors"].items():
            eligible = (masses>=band["lower_inclusive"]) & (masses<band["upper_exclusive"])
            cell = np.flatnonzero(eligible.any(axis=0))
            frame = np.argmax(eligible[:,cell],axis=0)
            atoms = (len(cell),len(atom_id))
            records[name] = dict(source_cell=cell,frame=frame,atom_id=atom_id,
                                 positions=np.empty((*atoms,3),np.float32),
                                 velocities=np.empty((*atoms,3),np.float32),
                                 smoothed_positions=np.empty((*atoms,3),np.float32),
                                 initial_member=np.empty(atoms,bool),component_id=np.empty(atoms,np.int32),
                                 n_core_pre=np.empty((len(cell),2),np.float32),
                                 **{k:np.empty(atoms,np.float32) for k in ("w_core","w_pre","q4_bar","q6_bar")})
        for t in range(n):
            if t:
                p,v,_,bar,_,_ = _integrate_verlet_segment(p,v,**args)
            for k,x in (("positions",p),("smoothed_positions",bar)):
                np.testing.assert_array_equal(x.cpu().numpy().astype(np.float16),f[k][t],err_msg=f"{tag}/{t}/{k}")
            for rec in records.values():
                at = np.flatnonzero(rec["frame"]==t)
                if len(at):
                    ix=rec["source_cell"][at]
                    for k,x in (("positions",p),("velocities",v),("smoothed_positions",bar)):
                        rec[k][at] = x[ix].cpu().numpy()
                    for k in ("component_id","w_core","w_pre","q4_bar","q6_bar","n_core_pre"):
                        rec[k][at] = f[k][t,ix]
                    rec["initial_member"][at] = f["largest_member"][t,ix]
            if t%50==0: print(tag,"recovered native frame",t,flush=True)
        with np.load(source/"final_state.npz") as final:
            for k,x in (("positions",p),("velocities",v),("cuda_rng",torch.cuda.get_rng_state())):
                np.testing.assert_array_equal(x.cpu().numpy(),final[k])
    out={}
    for name,rec in records.items():
        target=folder/(name+".npz")
        with target.with_suffix(".partial.npz").open("xb") as file:
            np.savez(file,**rec)
        target.with_suffix(".partial.npz").replace(target)
        out[name]={"file":target.name,"sha256":digest(target),
                   "represented_cell":rec["source_cell"].tolist(),
                   "missing_cell":np.flatnonzero(~np.isin(np.arange(p.shape[0]),rec["source_cell"])).tolist(),
                   "frames":rec["frame"].tolist()}
    save_json(folder/"manifest.json",dict(source_shard=tag,launch_sha256=receipt["sha256"],
                                          history_sha256=load_config(source/"complete.json")["history_sha256"],
                                          native_replayed_through_terminal=True,mass_selection=plan["anchors"],anchors=out))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--shard",required=True)
    a=parser.parse_args(); cfg=load_config(a.config,resolve_tokens=True)
    capture(resolve_path(cfg["output"]),a.shard)
