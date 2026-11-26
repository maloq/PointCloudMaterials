"""Verify complete launch selection from native histories and independent descendants for the LJ fate assay."""
import argparse

import h5py
import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .melt_cohort import verify
from .melt_replica_release import fingerprint, prior_launches
from .melt_replicates import digest


def release(root):
    verify(root)
    plan=load_config(root/"plan.json")
    manifest=load_config(root/"manifest.json")
    historical=prior_launches(root)
    spatial=load_config(root.parent/"lj3d-spatial-dynamics-20261126/manifest.json")
    historical.update(cell["initial_positions_sha256"] for shard in spatial["shards"] for cell in shard["parents"])
    new={p["initial_positions_sha256"] for shard in manifest["shards"] for p in shard["parents"]}
    if new & historical:
        raise ValueError("A new fate parent overlaps earlier N2048 launches")
    seeds=set()
    bands={name:{"parents":0,"missing":0,"draws":0} for name in plan["anchors"]}
    parent_lookup={}
    for batch in manifest["shards"]:
        tag=batch["shard"]
        parent_folder=root/tag
        anchor_manifest=load_config(parent_folder/"anchors/manifest.json")
        replay=load_config(parent_folder/"launch-replay.json")
        if not (replay["final_state_bitwise"] and anchor_manifest["native_replayed_through_terminal"]):
            raise ValueError(f"Incomplete replay {tag}")
        batch["launch_sha256"]=digest(parent_folder/"launch_state.npz")
        if batch["launch_sha256"]!=replay["sha256"] or batch["launch_sha256"]!=anchor_manifest["launch_sha256"] or batch["sha256"]!=anchor_manifest["history_sha256"]:
            raise ValueError(f"Changed parent archive {tag}")
        batch["final_state_sha256"]=digest(parent_folder/"final_state.npz")
        batch["anchors"]={}
        with h5py.File(parent_folder/"history.h5") as original:
            mass=original["n_core_pre"][:,:,0]
            atom_id=original["atom_id"][:]
            for band,window in plan["anchors"].items():
                rec=anchor_manifest["anchors"][band]
                file=parent_folder/"anchors"/rec["file"]
                if rec["sha256"]!=digest(file):
                    raise ValueError(f"Changed native anchor assignment {tag}/{band}")
                valid=(mass>=window["lower_inclusive"])&(mass<window["upper_exclusive"])
                parents=np.flatnonzero(valid.any(axis=0))
                missing=np.flatnonzero(~valid.any(axis=0))
                first=np.argmax(valid[:,parents],axis=0)
                np.testing.assert_array_equal(rec["represented_cell"],parents)
                np.testing.assert_array_equal(rec["missing_cell"],missing)
                np.testing.assert_array_equal(rec["frames"],first)
                bands[band]["parents"]+=len(parents)
                bands[band]["missing"]+=len(missing)
                branch_heads=[set() for _ in parents]
                outcomes=[]
                with np.load(file) as init:
                    np.testing.assert_array_equal(init["frame"],first)
                    np.testing.assert_array_equal(init["source_cell"],parents)
                    np.testing.assert_array_equal(init["atom_id"],atom_id)
                    for row,(cell,t) in enumerate(zip(parents,first)):
                        for k in ("positions","smoothed_positions"):
                            np.testing.assert_array_equal(init[k][row].astype(np.float16),original[k][t,cell])
                        for k in ("initial_member","component_id","w_core","w_pre","q4_bar","q6_bar","n_core_pre"):
                            np.testing.assert_array_equal(init[k][row],original["largest_member" if k=="initial_member" else k][t,cell])
                        parent_lookup.setdefault(f"{tag}/{cell}",[]).append(band)
                    for draw in range(plan["forecast"]["draws"]):
                        folder=root/"futures"/tag/band/f"draw-{draw:02d}"
                        future=folder/"history.h5"
                        done=load_config(folder/"complete.json")
                        expected=plan["forecast"]["seed_base"]+100*int(tag[-2:])+10*window["band_index"]+draw
                        if done["anchor_sha256"]!=rec["sha256"] or done["seed"]!=expected or expected in seeds or digest(future)!=done["history_sha256"]:
                            raise ValueError(f"Changed native branch or repeated seed {folder}")
                        seeds.add(expected)
                        with h5py.File(future) as f:
                            np.testing.assert_array_equal(f["atom_id"][:],atom_id)
                            np.testing.assert_array_equal(f["source_cell"][:],parents)
                            np.testing.assert_array_equal(f["frame"][:],first)
                            np.testing.assert_array_equal(f["initial_member"][:],init["initial_member"])
                            np.testing.assert_array_equal(f["step"][:],np.arange(plan["forecast"]["macros"]+1)*manifest["steps_per_macro"])
                            if f.attrs["dt_md"]!=manifest["dt_md"] or f.attrs["saved_frames"]!=(33 if len(parents) else 0):
                                raise ValueError(f"Incorrect fixed-duration branch {folder}")
                            if len(parents):
                                for k in ("positions","smoothed_positions"):
                                    np.testing.assert_array_equal(f[k][0],init[k].astype(np.float16))
                                np.testing.assert_array_equal(f["largest_member"][0],init["initial_member"])
                                for k in ("component_id","w_core","w_pre","q4_bar","q6_bar","n_core_pre"):
                                    np.testing.assert_array_equal(f[k][0],init[k])
                                for i,x in enumerate(f["positions"][1]):
                                    stamp=fingerprint(x)
                                    if stamp in branch_heads[i]: raise ValueError(f"Repeated branch path {folder}/{i}")
                                    branch_heads[i].add(stamp)
                        bands[band]["draws"]+=len(parents)
                        outcomes.append(dict(draw=draw,seed=expected,history=str(future.relative_to(root)),
                                             sha256=done["history_sha256"],final_state_sha256=digest(folder/"final_state.npz")))
                batch["anchors"][band]=dict(**rec,futures=outcomes)
    manifest.update(native_parent_count=len(new),prior_launch_count=len(historical),prior_overlap=0,
                    eligible_by_band=bands,parents_in_both_bands=sum(len(x)==2 for x in parent_lookup.values()),
                    candidate_selection=plan["selection"],band_definitions=plan["anchors"],forecast=plan["forecast"])
    save_json(root/"manifest.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True);a=parser.parse_args()
    cfg=load_config(a.config,resolve_tokens=True)
    release(resolve_path(cfg["output"]))
