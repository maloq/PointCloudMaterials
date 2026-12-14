"""Descriptive paired bootstrap on all unique non-training parents.

For each temperature, sample the same melt indices in MD and simulation.
Three model fits are drawn with replacement and reused across temperatures.
The 8 draws in a cell are integrated out, never counted as separate MD.
"""

import numpy as np
import pandas as pd
from tools.kinetics.report import OUT, SEEDS


def bootstrap(df, repetitions=10000, seed=413):
    rng = np.random.default_rng(seed)
    point = []
    uncertainty = []
    # Pilot is a subset of dev and must never be added here.
    sample = df[df.group.isin(["dev", "blind"]) & df.variant.isin(["coupled", "md"])]
    assert sample.parent.nunique() == 58
    assert not set(sample.parent) & set(df[df.group == "alltrain"].parent)
    for (mat, level), g in sample.groupby(["material", "level"]):
        temps = np.sort(g.T_K.unique())
        parents = 3 if mat == "Ni" else 4
        a = g.pivot(index=["T_K", "parent"], columns="fit", values="time")[[0, *SEEDS]]
        assert a.notna().all().all() and (a.groupby(level=0).size() == parents).all()
        scores = a.to_numpy().reshape(len(temps), parents, len(SEEDS) + 1)
        means = scores.mean(1)
        forecast = means[:, 1:].mean(-1)
        actual = means[:, 0]
        base = dict(
            material=mat,
            level=level,
            parents_per_T=parents,
            bootstrap_samples=repetitions,
            seed=seed,
        )
        # One shared resample of training seeds per curve.
        fit_ids = rng.integers(1, len(SEEDS) + 1, size=(repetitions, 1, len(SEEDS)))
        p = rng.integers(0, parents, size=(repetitions, len(temps), parents))
        y = scores[np.arange(len(temps))[None, :, None], p].mean(2)
        md = y[..., 0]
        sim = np.take_along_axis(y, fit_ids, axis=2).mean(2)

        def weights(values):
            is_min = np.isclose(values, values.min(1, keepdims=True), atol=1.0e-9, rtol=0.0)
            return is_min / is_min.sum(1, keepdims=True)

        wm, ws = weights(md), weights(sim)
        for k, t in enumerate(temps):
            point.append(
                dict(
                    **base,
                    T_K=t,
                    md=actual[k],
                    coupled=forecast[k],
                    md_lo=np.quantile(md[:, k], 0.025),
                    md_hi=np.quantile(md[:, k], 0.975),
                    sim_lo=np.quantile(sim[:, k], 0.025),
                    sim_hi=np.quantile(sim[:, k], 0.975),
                    md_min_weight=wm[:, k].mean(),
                    sim_min_weight=ws[:, k].mean(),
                )
            )
        error = np.abs(md - sim).mean(1)
        uncertainty.append(
            dict(
                **base,
                md_min=temps[actual.argmin()],
                model_min=temps[forecast.argmin()],
                shape=np.corrcoef(actual, forecast)[0, 1],
                mae_ps=np.abs(actual - forecast).mean(),
                mae_lo=np.quantile(error, 0.025),
                mae_hi=np.quantile(error, 0.975),
                same_min_weight=(wm * ws).sum(1).mean(),
            )
        )
    return pd.DataFrame(point), pd.DataFrame(uncertainty)


def figure(df):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink = "#182e49"
    teal = "#007b73"
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b9ccdb",
            "axes.titleweight": "bold",
            "xtick.color": ink,
            "ytick.color": ink,
            "text.color": ink,
            "axes.titlecolor": ink,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.5), gridspec_kw={"height_ratios": [1.45, 1]})
    fig.subplots_adjust(left=0.065, right=0.969, bottom=0.158, top=0.81, wspace=0.16, hspace=0.36)
    fig.text(0.05, 0.946, "TTT   /   Насколько устойчив минимум", fontsize=21, weight="bold")
    fig.text(
        0.05,
        0.903,
        "Все 58 расплавов вне обучения, включая диагностические. На каждую температуру приходится 3 расплава Ni и 4 расплава Al.",
        fontsize=11.4,
    )
    for col, (mat, cap) in enumerate([("Ni", 198), ("Al", 98)]):
        a, b = axes[:, col]
        g = df[(df.level == 0.1) & (df.material == mat)].sort_values("T_K")
        x = g.T_K.to_numpy()
        for ax in (a, b):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce6ee", lw=0.8)
            ax.tick_params(length=0, pad=6)
        a.set_title(f"{mat}   ·   среднее время до 10 %, пс", loc="left", pad=10)
        a.set_xticks(x)
        a.set_xlim(x.min() - 0.045 * np.ptp(x), x.max() + 0.045 * np.ptp(x))
        if col == 0:
            a.tick_params(axis="x", labelrotation=32, labelsize=9.5)
        a.set_ylim(0, cap * 1.065)
        a.set_yticks(range(0, cap + 3, 50 if mat == "Ni" else 25))
        b.set_title("Частота минимума в повторных выборках, %", loc="left", pad=9, fontsize=11.5)
        b.set_ylim(0, 105)
        b.set_yticks([0, 25, 50, 75, 100])
        b.set_xticks(np.arange(len(x)), x, fontsize=9.5)
        b.set_xlabel("Температура, К")
        for key, y, label, color, shift in [
            ("md", "md", "Молекулярная динамика", ink, -0.19),
            ("sim", "coupled", "Связанные поля", teal, 0.19),
        ]:
            a.fill_between(
                x,
                g[key + "_lo"].to_numpy(),
                g[key + "_hi"].to_numpy(),
                color=color,
                alpha=0.105,
                lw=0,
            )
            a.plot(x, g[y].to_numpy(), color=color, lw=2.3, marker="o", ms=5.5, label=label)
            b.bar(np.arange(len(x)) + shift, 100 * g[key + "_min_weight"], 0.36, color=color)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.861),
        frameon=False,
        ncol=2,
        fontsize=11.6,
    )
    fig.text(
        0.05,
        0.057,
        "Полосы показывают 2,5-й и 97,5-й процентили по 10 000 парных выборок расплавов и повторов обучения.",
        fontsize=10.4,
    )
    fig.text(
        0.05,
        0.027,
        "При отсутствии события учитывается граница окна в 198 пс для Ni или 98 пс для Al. Совпадающие минимумы делят вес поровну.",
        fontsize=10.4,
    )
    fig.savefig(OUT / "pooled.png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    d, s = bootstrap(pd.read_csv(OUT / "passages.csv"))
    d.to_csv(OUT / "pooled.csv", index=False, float_format="%.8g")
    s.to_csv(OUT / "stability.csv", index=False, float_format="%.8g")
    figure(d)
