"""Report phase times by melt, temperature and model, with both RMST and survival MLE TTT."""
import numpy as np
import pandas as pd


def temperature_table(frame):
    keys = ["material", "meter", "event"]
    draws = float(frame["draws"].iloc[0]) if "draws" in frame.columns and len(frame) else 1.0
    points = frame.groupby(keys + ["temperature"], as_index=False).agg(
        n=("parent", "size"),
        md=("truth_ps", "mean"),
        estimate=("estimate_ps", "mean"),
        true_rate=("truth", "mean"),
        rate=("pred", "mean"),
        first=("first", "mean"),
        false_positive=("fp", "sum"),
        miss=("miss", "sum"),
        _md_exp=("truth_ps", "sum"),
        _md_hits=("truth", "sum"),
        _sim_exp=("estimate_ps", "sum"),
        _sim_hits=("pred", "sum"),
        _censor=("truth_ps", "max"),
    )
    # Right-censored Poisson/MFPT survival MLE: tau_MLE(T) = sum(observed_time) / sum(hits).
    # For censored temperatures (hits == 0), record tau = NaN and 50% lower bound E / ln(2).
    ln2 = np.log(2.0)
    md_hits = points["_md_hits"].to_numpy(dtype=float)
    md_exp = points["_md_exp"].to_numpy(dtype=float)
    sim_hits = points["_sim_hits"].to_numpy(dtype=float) * draws
    sim_exp = points["_sim_exp"].to_numpy(dtype=float) * draws
    censor = points["_censor"].to_numpy(dtype=float)

    points["md_tau_mle_ps"] = np.where(md_hits > 0, md_exp / np.where(md_hits > 0, md_hits, 1.0), np.nan)
    points["sim_tau_mle_ps"] = np.where(sim_hits > 0, sim_exp / np.where(sim_hits > 0, sim_hits, 1.0), np.nan)
    points["md_censored"] = md_hits <= 0
    points["sim_censored"] = sim_hits <= 0
    points["md_lb_ps"] = np.where(md_hits <= 0, np.maximum(censor, md_exp / ln2), np.nan)
    points["sim_lb_ps"] = np.where(sim_hits <= 0, np.maximum(censor, sim_exp / ln2), np.nan)
    points = points.drop(columns=["_md_exp", "_md_hits", "_sim_exp", "_sim_hits", "_censor"])

    stats = []
    for key, group in points.groupby(keys):
        x, y = group.md.to_numpy(), group.estimate.to_numpy()
        tx, ty = group.md_tau_mle_ps.to_numpy(), group.sim_tau_mle_ps.to_numpy()

        def nose(v):
            finite = np.isfinite(v)
            if not finite.any():
                return np.nan
            vmin = np.nanmin(v)
            return group.temperature.iloc[int(np.nanargmin(v))] if np.isclose(v[finite], vmin).sum() == 1 else np.nan

        both = np.isfinite(tx) & np.isfinite(ty) & (tx > 0) & (ty > 0)
        if both.sum() >= 2:
            lx, ly = np.log10(tx[both]), np.log10(ty[both])
            log_rmse = float(np.sqrt(np.mean((ly - lx) ** 2)))
            log_corr = float(np.corrcoef(lx, ly)[0, 1]) if min(np.ptp(lx), np.ptp(ly)) > 1e-6 else np.nan
        else:
            log_rmse, log_corr = np.nan, np.nan

        stats.append(dict(zip(keys, key), n=group.n.sum(), md_rate=group.true_rate.mean(),
                          rate=group.rate.mean(), shape_ps=np.std(y - x), flat_ps=np.std(x),
                          correlation=np.corrcoef(x, y)[0, 1] if min(np.ptp(x), np.ptp(y)) > 1e-6 else np.nan,
                          rmse_ps=np.mean((x - y) ** 2) ** 0.5, md_min=nose(x), sim_min=nose(y),
                          md_range_ps=np.ptp(x), sim_range_ps=np.ptp(y),
                          log10_rmse_dec=log_rmse, log10_corr=log_corr, log10_n_both=int(both.sum()),
                          md_nose_mle_K=nose(tx), sim_nose_mle_K=nose(ty)))
    return points, pd.DataFrame(stats)
