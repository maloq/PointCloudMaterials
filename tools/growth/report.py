"""Report phase times by melt, temperature and model, with the original censoring rule."""
import numpy as np
import pandas as pd


def temperature_table(frame):
    keys = ["material", "meter", "event"]
    points = frame.groupby(keys + ["temperature"],as_index=False).agg(
        n=("parent","size"),md=("truth_ps","mean"),estimate=("estimate_ps","mean"),
        true_rate=("truth","mean"),rate=("pred","mean"),first=("first","mean"),
        false_positive=("fp","sum"),miss=("miss","sum"))
    stats = []
    for key, group in points.groupby(keys):
        x, y = group.md.to_numpy(), group.estimate.to_numpy()
        def nose(v):
            return group.temperature.iloc[v.argmin()] if np.isclose(v,v.min()).sum()==1 else np.nan
        stats.append(dict(zip(keys, key), n=group.n.sum(), md_rate=group.true_rate.mean(),
                          rate=group.rate.mean(), shape_ps=np.std(y-x), flat_ps=np.std(x),
                          correlation=np.corrcoef(x,y)[0,1] if min(np.ptp(x),np.ptp(y))>1e-6 else np.nan,
                          rmse_ps=np.mean((x-y)**2)**0.5, md_min=nose(x), sim_min=nose(y),
                          md_range_ps=np.ptp(x), sim_range_ps=np.ptp(y)))
    return points,pd.DataFrame(stats)
