"""Continuum overlap baseline. Run at motion_v2 root. No physical particle correlations."""
from pathlib import Path
import numpy as np
import pandas as pd

def radius2(side):
    v = np.minimum(np.arange(side),side-np.arange(side))**2
    return v[:,None,None]+v[None,:,None]+v[None,None,:]

def reference(pitch, scale, n):
    d2 = radius2(8*n) * (pitch/n)**2
    if scale == 'wide':
        sigma = 1.25
        kernel = np.exp(-0.5*d2/sigma**2)*(d2 <= min(2.75*sigma,0.49*8*pitch)**2)
    else:
        kernel = np.maximum(1-d2/pitch**2,0)**2
    auto = np.fft.irfftn(np.abs(np.fft.rfftn(kernel))**2)[::n,::n,::n]
    centered = auto - auto.mean()
    c = centered / centered[0,0,0]
    dist = radius2(8)*pitch**2
    def shell(r):
        w = np.maximum(1-dist/r**2,0)**2*(dist>0)
        return (c*w).sum()/w.sum()
    spec = np.fft.fftn(c).real
    return shell(2.4),shell(3.6),spec[radius2(8)>=9].sum()/spec.sum()

data = pd.read_csv("motion/eval/lj-base-42/lj/physics.csv.gz")
cache = {}
rows = []
for r in data.query("channel=='q6' and blind==True and kind=='md'").itertuples():
    with np.load(Path("information/check") / f"{r.parent}.npz") as z:
        pitch = float(z["pitch"])
    for scale in ["compact","wide"]:
        for n in [6,10]:
            key = (pitch,scale,n)
            if key not in cache:
                cache[key] = reference(*key)
            rows.append([r.parent, r.temperature, pitch, scale, n, *cache[key]])
print(pd.DataFrame(rows,columns="parent temperature pitch scale subdivisions inner0 outer0 high_share".split()).to_csv(index=False,float_format="%.9g"),end="")
