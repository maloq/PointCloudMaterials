"""Read-only CPU diagnostic from the motion_v2 run root, PYTHONPATH set to that root.
Print one CSV row per arm, development-independent check melt, scale, and q6 statistic.
"""
from pathlib import Path
import sys
import pandas as pd
import torch
from tools.motion.fit import get
from tools.information.noise import batch, DRAWS
from fibwm.collective import measure
from fibwm.geometry import geometry

TAGS = ["base", "loss", "signed_loss"]
LAGS = (0, 1, 4, 16)

def forecasts(model, slow, x, pitch, seed):
    torch.manual_seed(seed)
    history = x[:, :16]
    state, _, _ = model.initialize(history, pitch)
    modes, _, _ = slow.initialize(measure(history))
    drive = slow.drive(slow.advance(modes, 80)[0]).repeat_interleave(DRAWS, 0)
    def repeat(v):
        return v.repeat_interleave(DRAWS, 0)
    geo = state.geometry
    geo = geo._replace(radial=repeat(geo.radial), color=repeat(geo.color), inner=repeat(geo.inner))
    state = state._replace(z=repeat(state.z), env=repeat(state.env), geometry=geo)
    assert not model.cfg.forcing_share
    frames = []
    for t in range(80):
        state, _ = model.step(state, driving=drive[:, t])
        frames.append(state.z)
    y = model.decode(state._replace(z=torch.stack(frames, 1)))
    return y[..., 28:41].unflatten(0,(len(history), DRAWS))

def stats(q, pitch):
    n, reps = q.shape[:2]
    d = q.flatten(0, 1).diff(dim=1)
    d = d - d.mean(2, keepdim=True)
    geo = geometry(8, pitch.repeat_interleave(reps), 3.6, 2.8, 0.75)
    def avg(a):
        return a.reshape(n, reps).mean(1).numpy()
    def dot(u,v):
        return (u*v).sum((1,2,3))
    out = {}
    power = torch.fft.fftn(d.unflatten(2, (8,8,8)),dim=(2,3,4),norm="ortho").abs().square()
    k = torch.fft.fftfreq(8)*8
    high = k[:,None,None].square()+k[None,:,None].square()+k[None,None,:].square() >= 9
    for name, mask in (("hi", high),("lo", ~high)):
        out[name+"_power"] = avg(power[:,:,mask].sum((1,2,3))/(79*512))
    out["high_share"] = out["hi_power"]/(out["hi_power"]+out["lo_power"])
    for kind, a in (("self",d), ("inner",geo.inner_neighbors(d)), ("outer",geo.neighbors(d))):
        for lag in LAGS:
            u = d[:,lag:]
            z = d[:,:u.shape[1]]
            out[kind+str(lag)] = avg(dot(u,a[:,:u.shape[1]])/(dot(u,u)*dot(z,z)).sqrt())
    return out

@torch.inference_mode()
def main():
    ref = pd.read_csv("motion/eval/lj-base-42/lj/physics.csv.gz")
    check = ref.query("channel=='q6' and blind==True and kind=='md'").sort_values("parent")
    assert len(check) == check.parent.nunique() == 32
    paths = [Path("information/check") / f"{parent}.npz" for parent in check.parent]
    fitted = {tag:get("lj",tag,42,"cpu") for tag in TAGS}
    for model, ck, slow, sc in fitted.values():
        assert not set(check.parent).intersection(a["seed"] for a in ck["sources"] + sc["sources"])
    out = []
    for i in range(0,len(paths),4):
        x, pitch, _, rows = batch(paths[i:i+4],dev="cpu")
        assert all(r["material"]=="LJ" and r["blind"] for r in rows)
        for tag in ["MD"] + TAGS:
            if tag == "MD":
                values = x[:,None,16:,...,28:41]
            else:
                model, _, slow, _ = fitted[tag]
                values = forecasts(model,slow,x,pitch,218051+i)
            for s, scale in enumerate(("compact","wide")):
                q = values[...,s,:]
                for field, a in (("norm",q.norm(dim=-1,keepdim=True)),("multipole",q)):
                    block = pd.DataFrame(stats(a,pitch))
                    assert block.notna().all().all()
                    out.append(pd.concat([pd.DataFrame(rows),block],axis=1).assign(
                        arm=tag,scale=scale,field=field,seed=42,step_tau=0.1,history_raw=17,
                        history_fields=16,history_tau=1.6,steps=80,forecast_tau=8,draws=values.shape[1]))
    data = pd.concat(out,ignore_index=True)
    read = data.query("arm=='MD' and field=='norm' and scale=='wide'").sort_values("parent")
    assert (abs(read.self1.values-check.d1.values)<1e-5).all()
    assert (abs(read.high_share.values-check.space_high.values)<1e-5).all()
    data.to_csv(sys.stdout, index=False, float_format="%.9g")

if __name__=="__main__":
    main()
