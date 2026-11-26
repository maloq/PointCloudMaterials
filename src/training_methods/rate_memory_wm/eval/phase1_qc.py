"""Phase 1 3D Lennard-Jones Spontaneous Nucleus-Birth Dataset QC, Pre-Birth Diagnostics, and Pathway Plotting."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr

from src.runtime.config import save_csv, save_json
from src.runtime.paths import resolve_path


def run_phase1_lj3d_qc(zarr_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Verify Phase 1 spontaneous pure-melt birth DoD and export 4-panel pre-birth diagnostic plots + tables."""
    zpath = resolve_path(zarr_path)
    out = resolve_path(output_dir)
    plots_dir = out / "plots"
    tables_dir = out / "tables"
    tech_dir = out / "technical"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    tech_dir.mkdir(parents=True, exist_ok=True)

    store = zarr.open_group(str(zpath), mode="r")
    meta = dict(store.attrs.get("metadata", {}))
    if meta.get("protocol") != "spontaneous_pure_melt_birth_backtracking":
        from .phase1_melt_qc import run_phase1_lj3d_qc as run_melt_qc
        return run_melt_qc(zpath, out)
    p_comm = np.asarray(store["p_committor"][:])            # [N_anc]
    ncp_curr = np.asarray(store["n_core_pre_curr"][:])      # [N_anc, 2]
    ncp_fut = np.asarray(store["n_core_pre_fut"][:])        # [N_anc, M_sw, K, 2]
    dp_grid = np.asarray(store["dp_target"][:])             # [N_anc, G^3]
    split = np.asarray(store["split"][:])

    n_total = len(p_comm)
    pre_mask = ncp_curr[:, 0] <= 5.0
    n_prebirth = int(pre_mask.sum())
    n_trans = int(((p_comm >= 0.15) & (p_comm <= 0.85)).sum())
    n_prebirth_trans = int((pre_mask & (p_comm >= 0.15) & (p_comm <= 0.85)).sum())
    n_prebirth_active = int((pre_mask & (p_comm >= 0.15)).sum())

    # Correlation between prestructured shell n_pre(0) and birth committor p_B strictly inside crystal-free liquid (n_core <= 5)!
    if n_prebirth >= 5 and np.std(p_comm[pre_mask]) > 1e-6 and np.std(ncp_curr[pre_mask, 1]) > 1e-6:
        prebirth_npre_pcomm_corr = float(np.corrcoef(ncp_curr[pre_mask, 1], p_comm[pre_mask])[0, 1])
    else:
        prebirth_npre_pcomm_corr = 0.0

    # Assemble all trajectory points (t=0..K) for 2D empirical path density -ln P(n_core, n_pre)
    curr_rep = np.broadcast_to(ncp_curr[:, None, None, :], (n_total, ncp_fut.shape[1], 1, 2))
    all_paths = np.concatenate([curr_rep, ncp_fut], axis=2)  # [N_anc, M_sw, K+1, 2]
    pts_all = all_paths.reshape(-1, 2)

    max_core_plot = max(60.0, float(np.quantile(pts_all[:, 0], 0.995)) * 1.05)
    max_pre_plot = max(120.0, float(np.quantile(pts_all[:, 1], 0.995)) * 1.05)
    core_edges = np.linspace(0.0, max_core_plot, 52)
    pre_edges = np.linspace(0.0, max_pre_plot, 52)
    hist2d, _, _ = np.histogram2d(pts_all[:, 0], pts_all[:, 1], bins=[core_edges, pre_edges])
    prob2d = hist2d / max(float(hist2d.sum()), 1.0)
    neg_ln_p = np.where(prob2d > 0, -np.log(np.maximum(prob2d, 1e-12)), np.nan)
    neg_ln_p = neg_ln_p - np.nanmin(neg_ln_p)

    ridge_x, ridge_y = [], []
    for bi in range(len(core_edges) - 1):
        c_lo, c_hi = core_edges[bi], core_edges[bi + 1]
        sel = (pts_all[:, 0] >= c_lo) & (pts_all[:, 0] < c_hi)
        if np.sum(sel) >= 20:
            ridge_x.append(0.5 * (c_lo + c_hi))
            ridge_y.append(float(np.mean(pts_all[sel, 1])))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=160)

    # Panel A: Birth Committor histogram (All anchors + Crystal-Free Pre-Birth overlay n_core <= 5!)
    ax = axes[0, 0]
    ax.hist(p_comm, bins=16, range=(0.0, 1.0), color="#2b5c8f", edgecolor="white", alpha=0.80, label=f"All anchors (N={n_total})")
    ax.hist(
        p_comm[pre_mask],
        bins=16,
        range=(0.0, 1.0),
        color="#e76f51",
        edgecolor="white",
        alpha=0.82,
        label=f"Crystal-free liquid $n_{{\\mathrm{{core}}}}(0) \\le 5$ (N={n_prebirth})",
    )
    ax.axvspan(0.15, 0.85, color="#f4a261", alpha=0.18, label=f"0.15<=p_B<=0.85: {n_trans} ({n_prebirth_trans} pre-birth!)")
    ax.set_xlabel("Spontaneous Birth Committor $\\hat{p}_{\\mathrm{birth}} = N_{\\mathrm{born}} / 32$")
    ax.set_ylabel("Anchor Count")
    ax.set_title("(a) Spontaneous Pure-Melt Birth Committor Coverage")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: 2D Empirical Surface -ln P(n_core, n_pre) + Prestructured Pathway Ridge
    ax = axes[0, 1]
    mesh = ax.pcolormesh(core_edges, pre_edges, neg_ln_p.T, cmap="viridis_r", shading="auto")
    if ridge_x:
        ax.plot(ridge_x, ridge_y, color="#e63946", lw=2.5, label="Mean pathway $\\langle n_{\\mathrm{pre}} \\mid n_{\\mathrm{core}} \\rangle$")
    fig.colorbar(mesh, ax=ax, label="$-\\ln P(n_{\\mathrm{core}}, n_{\\mathrm{pre}})$ [shifted]")
    ax.set_xlabel("Crystalline Core Mass $n_{\\mathrm{core}}$")
    ax.set_ylabel("Prestructured Liquid Shell Mass $n_{\\mathrm{pre}}$")
    ax.set_title("(b) Prestructured Liquid Assembly Preceding Nucleus Birth")
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Initial Anchor (n_core(0), n_pre(0)) colored by Birth Committor (zooming clearly into pre-birth + onset!)
    ax = axes[1, 0]
    sc = ax.scatter(ncp_curr[:, 0], ncp_curr[:, 1], c=p_comm, cmap="coolwarm", s=24, alpha=0.88, vmin=0.0, vmax=1.0)
    ax.axvline(5.0, color="black", ls="--", lw=1.2, label="Pre-birth boundary $n_{\\mathrm{core}}=5$")
    fig.colorbar(sc, ax=ax, label="Birth Committor $\\hat{p}_{\\mathrm{birth}}$")
    ax.set_xlabel("Initial Crystalline Core $n_{\\mathrm{core}}(0)$")
    ax.set_ylabel("Initial Prestructured Shell $n_{\\mathrm{pre}}(0)$")
    ax.set_title(f"(c) Pre-Birth Predetermination ($r(n_{{\\mathrm{{pre}}}}, \\hat p_B \\mid n_{{\\mathrm{{core}}}}\\le 5) = {prebirth_npre_pcomm_corr:.2f}$)")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: Pre-Birth Committor vs Prestructured Shell strictly inside Crystal-Free Liquid (n_core <= 5)!
    ax = axes[1, 1]
    ax.scatter(
        ncp_curr[pre_mask, 1],
        p_comm[pre_mask],
        c=dp_grid[pre_mask].min(axis=-1),
        cmap="plasma_r",
        s=24,
        alpha=0.85,
    )
    ax.set_xlabel("Pre-Birth Prestructured Liquid Mass $n_{\\mathrm{pre}}(0)$  [$n_{\\mathrm{core}}(0) \\le 5$]")
    ax.set_ylabel("Birth Committor $\\hat{p}_{\\mathrm{birth}}$")
    ax.set_title("(d) Crystal-Free Liquid Destiny vs Precursor Mass (color = min cell $DP$)")

    fig.tight_layout()
    plot_path = plots_dir / "phase1_spontaneous_birth_diagnostics.png"
    fig.savefig(plot_path)
    plt.close(fig)

    summary_row = {
        "n_anchors": n_total,
        "n_train": int((split == 0).sum()),
        "n_test": int((split != 0).sum()),
        "seeded": False,
        "n_spontaneous_born_parents": meta.get("n_spontaneous_born_parents"),
        "n_prebirth_ncore_le_5": n_prebirth,
        "n_transition_015_085": n_trans,
        "n_prebirth_transition_015_085": n_prebirth_trans,
        "n_prebirth_p_ge_015": n_prebirth_active,
        "prebirth_npre_pcomm_corr": prebirth_npre_pcomm_corr,
        "p_committor_min": float(p_comm.min()),
        "p_committor_median": float(np.median(p_comm)),
        "p_committor_max": float(p_comm.max()),
        "dod_transition_ge_150_passed": bool(n_trans >= 150),
    }
    save_csv(tables_dir / "phase1_summary.csv", [summary_row])
    (tables_dir / "METRICS.md").write_text(
        "# Phase 1 Spontaneous Pure-Melt Nucleus-Birth QC Metrics\n\n"
        "- `seeded`: Always `False` (100% pure high-T melt initialization at $T^*=6.0$, zero crystal seeds).\n"
        "- `n_prebirth_ncore_le_5`: Crystal-free liquid anchors strictly satisfying $n_{\\mathrm{core}}(0) \\le 5$.\n"
        "- `n_prebirth_transition_015_085`: Crystal-free liquid anchors ($n_{\\mathrm{core}}(0) \\le 5$) with $0.15 \\le \\hat{p}_{\\mathrm{birth}} \\le 0.85$.\n"
        "- `prebirth_npre_pcomm_corr`: Pearson correlation between $n_{\\mathrm{pre}}(0)$ and $\\hat{p}_{\\mathrm{birth}}$ strictly inside $n_{\\mathrm{core}}(0) \\le 5$.\n",
        encoding="utf-8",
    )
    receipt = {
        "zarr_path": str(zpath),
        "plot_path": str(plot_path),
        "summary": summary_row,
        "zarr_arrays": {k: {"shape": list(store[k].shape), "dtype": str(store[k].dtype)} for k in store.array_keys()},
        "metadata": meta,
    }
    save_json(tech_dir / "phase1_receipt.json", receipt)
    return receipt
