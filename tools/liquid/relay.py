"""Run on the VPN workstation. Stream whitelisted bundles between clusters, verify before publication."""
import json
from pathlib import Path
import subprocess as sp
import sys
import time

version="liquid_v2" if "--v2" in sys.argv else "liquid_v1"
OUT=Path("runs")/version
G=f"/home/ids/vmorozov/ml_world_models_20261207/runs/{version}/liquid/packets"
H=f"/data/materials_rev_20261209/runs/{version}/liquid"
ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=90","-o","ServerAliveInterval=30",
     "-o","ServerAliveCountMax=6"]
gw=ssh+["gpu-gw"]
if version=="liquid_v2":
    gw=ssh+["work-pc"]
    G="/home/tehbek/materials_rev_20261209/runs/liquid_v2/liquid/packets"
h=ssh+["-p","40125","root@10.0.116.16"]
records=json.loads((OUT/"cases.json").read_text())
if version=="liquid_v2":
    assert records[:234]==json.loads(Path("runs/liquid_v1/cases.json").read_text())
    records=records[234:]
allowed={int(x["parent"]) for x in records}
assert len(allowed)==(172 if version=="liquid_v2" else 234)
def marked(host,path):
    return {int(i) for i in sp.check_output(host+[f"cd {path} && find . -maxdepth 1 -name '*.sha' -printf '%f\\n'"],
            stdin=sp.DEVNULL,timeout=220).decode().replace(".sha","").split() if i.isdecimal()}

def send(batch):
    names=" ".join(f"{i}.npz {i}.sha" for i in batch)
    # Restrict the remote receiver to numbered files. stdin is a binary pipe.
    dest=f"cd {H} && tar xf - -C incoming -- {names} && cd .. && /root/wildfires-h200-env/bin/python -m tools.liquid.receive "+' '.join(map(str,batch))
    with sp.Popen(gw+[f"cd {G} && tar cf - -- {names}"],stdin=sp.DEVNULL,stdout=sp.PIPE) as src:
        try:
            p=sp.run(h+[dest],stdin=src.stdout,timeout=1400)
            if p.returncode or src.wait(timeout=45):raise RuntimeError("interrupted batch")
        finally:
            if src.poll() is None:src.kill()

if __name__=="__main__":
    priority=[int(x) for x in sys.argv[1:] if x!="--v2"]
    if not set(priority)<=allowed:
        raise ValueError("Unknown training parent")
    deadline=time.monotonic()+48*3600
    while time.monotonic()<deadline:
        try:
            available=marked(gw,G)&allowed
            if not available:
                time.sleep(120)
                continue
            done=marked(h,H+"/packets")&allowed
            if allowed<=done:
                print("Verified",len(allowed),flush=True)
                break
            waiting=available-done
            todo=[r["parent"] for r in records if r["parent"] in waiting]
            todo.sort(key=lambda i:i not in priority)
            if todo:
                print(time.strftime("%FT%T"),"packets remaining",len(todo),flush=True)
                # Publish each trajectory separately even on a slow VPN.
                for i,parent in enumerate(todo,1):
                    send([parent])
                    print(time.strftime("%FT%T"),len(done)+i,parent,flush=True)
                continue
        except (OSError,sp.SubprocessError,RuntimeError) as e:
            print("RETRY",repr(e),flush=True)
        time.sleep(45)
    else:
        raise TimeoutError("Missing bundles, see Slurm logs")
