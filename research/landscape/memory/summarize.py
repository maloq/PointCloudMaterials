"""Run locally with Python, NumPy and Matplotlib after audit.py."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
TAGS = ["MD", "base", "loss", "signed_loss"]
FIELDS = ["norm", "multipole"]
SCALES = ["wide", "compact"]
STAT = ["self1","self4","inner0","inner1","inner4","inner16","outer0","outer1","outer4","outer16","high_share","hi_power","lo_power"]
with (ROOT / 'lj.csv').open() as f:
    data = list(csv.DictReader(f))
assert len(data) == 512
parents = sorted(set((float(r['temperature']),int(r['parent'])) for r in data))
assert len(parents)==32 and len(set(t for t,p in parents))==8
rng = np.random.default_rng(20261213)
ids = np.arange(len(parents))
boot = np.hstack([rng.choice(sub, (5000, len(sub)), replace=True)
                  for sub in np.split(ids,8)])
assert all(len({parents[i][0] for i in sub})==1 for sub in np.split(ids,8))

def series(tag, scale, field):
    vals = {(float(r["temperature"]),int(r["parent"])):r for r in data
            if (r['arm'],r['scale'],r['field'])==(tag,scale,field)}
    assert len(vals)==32
    return np.array([[float(vals[key][k]) for k in STAT] for key in parents])

def table(x, label, base, scale, field):
    m = x.mean(axis=0)
    low, high = np.quantile(x[boot].mean(axis=1),[0.025,0.975],axis=0)
    for k, a, b, c in zip(STAT,m,low,high):
        yield [label, base, scale, field,k,a,b,c]

with (ROOT / 'summary.csv').open('w',newline='') as f:
    out = csv.writer(f)
    out.writerow(['model','minus','scale','field','metric','mean','lo95','hi95'])
    for scale in SCALES:
        for field in FIELDS:
            samples = [series(t,scale,field) for t in TAGS]
            for i, t in enumerate(TAGS):
                out.writerows(table(samples[i],t,'',scale,field))
                if i:
                    out.writerows(table(samples[i]-samples[0],t,TAGS[0],scale,field))
                if i>=2:
                    out.writerows(table(samples[i]-samples[i-1],t,TAGS[i-1],scale,field))
            print(scale,field)
            print(' '.join(STAT))
            print(np.round(np.array([x.mean(axis=0) for x in samples]),6))

# At a given delay the separable covariance of independent local processes,
# after an identical linear spatial filter, is K(r) times the one-site ACF.
# Also compare with the empirical zero-lag cross moment instead of a fixed K.
with (ROOT / 'overlap.csv').open() as f:
    geometry = {(int(r["parent"]),r["scale"]):r for r in csv.DictReader(f) if r["subdivisions"]=='10'}
with (ROOT / 'separation.csv').open('w',newline='') as f:
    out = csv.writer(f)
    out.writerow(['model','scale','kernel','lag','actual','overlap_local','diff','lo95','hi95','diff_empirical','lo95_empirical','hi95_empirical'])
    for scale in SCALES:
        for t in TAGS:
            y = series(t, scale, 'multipole')
            for size in ['inner','outer']:
                k = np.array([float(geometry[(p,scale)][size+'0']) for _,p in parents])
                for lag in (1,4):
                    v = y[:,STAT.index(size+str(lag))]
                    w = y[:,STAT.index('self'+str(lag))]
                    simple = k*w
                    emp = y[:,STAT.index(size+'0')]*w
                    def summary(x):
                        return [x.mean(), *np.quantile(x[boot].mean(1),[0.025,0.975])]
                    out.writerow([t, scale, size, lag, v.mean(),simple.mean(), *summary(v-simple),*summary(v-emp)])
