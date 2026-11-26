"""Matplotlib plotting and Markdown reporting isolated from numerical evaluators."""
import numpy as np

from .statistics import source_values


def plot_latent_and_paths(out, diagnostic, retention, examples, forecast, *, dt_ps, history, horizon, regimes, plotting_cfg, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plots = out / 'plots'
    plots.mkdir(parents=True, exist_ok=True)
    dpi = int(plotting_cfg['dpi'])
    alpha = float(plotting_cfg['alpha'])
    scatter_max = int(plotting_cfg['scatter_max'])
    n_show = int(plotting_cfg['examples'])

    projected = (retention['latent'] - diagnostic['train_projection_mean']) @ diagnostic['train_projection']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    rng = np.random.default_rng(seed)
    show = rng.choice(len(projected), min(scatter_max, len(projected)), replace=False)
    for ax, color, title in zip(
        axes,
        [retention['crystal'], retention['raw_order'][:, 0]],
        ['Observed crystalline center', 'Observed averaged bond order q̄₆'],
    ):
        sc = ax.scatter(projected[show, 0], projected[show, 1], c=color[show], s=3, alpha=0.5, cmap='viridis', rasterized=True)
        fig.colorbar(sc, ax=ax)
        ax.set_title(title)
        ax.set_xlabel('Latent PC 1 (train)')
        ax.set_ylabel('Latent PC 2')
    fig.savefig(plots / 'latent_order.png', dpi=dpi)
    plt.close(fig)

    if examples:
        total_frames = history + horizon
        fig, axes = plt.subplots(len(examples), 1, figsize=(10, max(3, 2.5 * len(examples))), squeeze=False, constrained_layout=True)
        times = np.arange(1, horizon + 1) * dt_ps
        full_times = np.arange(total_frames) * dt_ps - (history - 1) * dt_ps
        for ax, ex in zip(axes[:, 0], examples):
            truth = ex['truth'][:, 0]
            samples = ex['samples'][:, :, 0]
            ax.plot(full_times, truth, color='black', linewidth=1.4, label='Saved MD')
            if ex['invalid_raw_paths']:
                ax.text(0.02, 0.9, 'Raw decoding overflow; forecast omitted', transform=ax.transAxes)
            else:
                for sample in samples[:n_show]:
                    ax.plot(times, sample, color='#5d9fbd', alpha=alpha, linewidth=0.6)
                ax.fill_between(times, *np.quantile(samples, [0.05, 0.95], axis=0), color='#5d9fbd', alpha=alpha)
                ax.plot(times, samples.mean(0), color='#267596', label='Ensemble mean')
            ax.axvline(0, color='gray', linestyle=':')
            ax.set_ylabel('q̄₆')
            ax.set_title(f"{ex['regime']}: atom {ex['center']}")
        axes[0, 0].legend()
        axes[-1, 0].set_xlabel('Time from snapshot (ps)')
        fig.savefig(plots / 'order_trajectories.png', dpi=dpi)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    grid = np.arange(1, horizon + 1) * dt_ps
    for regime in regimes:
        chosen = (forecast['regimes'] == regime) & forecast['risk']
        if not chosen.any():
            continue
        for col, (label, entry) in enumerate([('Saved MD', forecast['truth_entry']), ('Generated', forecast['sample_entry'])]):
            curve = np.array([(entry[chosen] <= k).reshape(chosen.sum(), -1).mean(1) for k in range(1, horizon + 1)]).T
            _, grouped = source_values(curve, forecast['ancestors'][chosen])
            axes[col].plot(grid, grouped.mean(0), label=regime)
            axes[col].set_title(label + ' local persistent crystal entry')
    for ax in axes:
        ax.set_ylim(0, 1)
        ax.set_xlabel('Time from snapshot (ps)')
        ax.set_ylabel('Conditional cohort first-entry fraction')
        ax.legend()
    fig.savefig(plots / 'local_crystallization.png', dpi=dpi)
    plt.close(fig)


def plot_ordering_examples(out, examples, *, dt_ps, horizon, plotting_cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not examples:
        return
    dpi = int(plotting_cfg['dpi'])
    alpha = float(plotting_cfg['alpha'])
    n_show = int(plotting_cfg['examples'])
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), squeeze=False)
    times = np.arange(1, horizon + 1) * dt_ps
    for ax, ex in zip(axes.flat, examples):
        ys = ex['samples'][..., 0]
        ax.plot(times, ys[:n_show].T, alpha=alpha, color='tab:blue')
        ax.plot(times, ex['truth'][:, 0], color='black', label='MD')
        ax.plot(times, ys.mean(0), color='tab:blue', label='sample mean')
        ax.set_title(ex['row']['regime'])
        ax.set_xlabel('Future offset (ps)')
    axes[0, 0].legend()
    fig.tight_layout()
    (out / 'plots').mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'plots/order-trajectories.png', dpi=dpi)
    plt.close(fig)


def plot_preordering_memory(c, rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    pcfg = c['preordering']
    decision_mask = pcfg['decision']['mask']
    primary_q = pcfg['primary_quantile']
    methods = tuple(pcfg['methods'])
    dpi = int(c['plotting']['dpi'])

    def _is_primary(r):
        return r.get('mask') in (decision_mask, None) and r.get('quantile') in (primary_q, None)

    treatments = sorted({r['name'] for r in rows if r['level'] == 'treatment'})
    if not treatments:
        return
    panels = [
        ('memory', 'anchored_ordered_probability', dict(stratum='origin_ordered'), 'P(ordered at lag | ordered at origin)'),
        ('memory', 'anchored_ordered_probability', dict(stratum='origin_unordered'), 'P(ordered at lag | not ordered at origin)'),
        ('values', 'anchored_correlation', dict(quantity='qbar6'), 'corr(qbar6 origin, qbar6 lag)'),
        ('values', 'anchored_correlation', dict(quantity='coherence'), 'corr(coherence origin, lag)'),
        ('dwell', 'episode_survival', {}, 'P(complete episode >= L)'),
    ]
    (out / 'plots').mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(treatments), len(panels), figsize=(4.2 * len(panels), 3 * len(treatments)), squeeze=False)
    colors = dict(md='black', model='tab:blue', shuffled='tab:orange')
    for i, tr in enumerate(treatments):
        for j, (table, metric, match, title) in enumerate(panels):
            ax = axes[i, j]
            x_key = 'length_ps' if table == 'dwell' else 'lag_ps'
            for method in ('md', *methods):
                curve = sorted(
                    (r[x_key], r['value'], r['lo'], r['hi'])
                    for r in rows
                    if r['table'] == table and r['metric'] == metric and r['method'] == method
                    and r['level'] == 'treatment' and r['name'] == tr and _is_primary(r)
                    and all(r.get(k) == v for k, v in match.items()) and r['value'] is not None
                )
                if curve:
                    x, y, lo, hi = map(np.asarray, zip(*curve))
                    ax.plot(x, y, color=colors[method], label=method)
                    ax.fill_between(x, lo, hi, color=colors[method], alpha=0.2)
            ax.set_title(f'{tr}\n{title}', fontsize=8)
            ax.set_xlabel('episode length L (ps)' if table == 'dwell' else 'lag after origin (ps)')
            if table == 'dwell':
                ax.set_yscale('log')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'plots/memory.png', dpi=dpi)
    plt.close(fig)


def write_preordering_readme(c, verdict, missing, out):
    pcfg = c['preordering']
    lines = [
        '# Pre-ordered liquid: conditional fidelity',
        '',
        f"Primary definition: {pcfg['decision']['mask']} crystalline mask, train-liquid quantile {pcfg['primary_quantile']}. "
        'Skills are 1 - MSE/MSE_baseline of per-window future ordered occupancy, whole-ancestor intervals.',
        '',
        '| Treatment | Quantile | Horizon (ps) | Verdict | Skill vs climatology [lo] | vs shuffled history [lo] | '
        'vs origin values [lo] | vs history regression [lo] | Memory gap [95%] |',
        '|---|---:|---:|---|---:|---:|---:|---:|---|',
    ]

    def _fmt(v):
        return 'n/a' if v is None else f'{v:.3f}'

    def _skill(v, b):
        return f"{_fmt(v['skill_vs_' + b])} [{_fmt(v['skill_vs_' + b + '_lo'])}]"

    for v in sorted(verdict, key=lambda r: (not r['primary'], r['quantile'], r['name'], r['horizon_ps'])):
        if v['level'] == 'treatment':
            lines.append(
                f"| {v['name']} | {v['quantile']}{' (primary)' if v['primary'] else ''} | {v['horizon_ps']} | "
                f"{v['verdict']} | {_skill(v, 'climatology')} | {_skill(v, 'shuffled')} | {_skill(v, 'origin_values')} | "
                f"{_skill(v, 'history_regression')} | "
                f"{_fmt(v['memory_gap'])} [{_fmt(v['memory_gap_lo'])}, {_fmt(v['memory_gap_hi'])}] |"
            )
    if missing:
        lines += ['', 'Missing or failed stages: ' + ', '.join(missing)]
    lines += ['', 'Tables: `tables/`; curves: `plots/memory.png`; machine summary: `results.json`.']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
