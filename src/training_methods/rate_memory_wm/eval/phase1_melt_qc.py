"""Phase 1 3D Lennard-Jones Swarm Dataset QC, Definition-of-Done Verification, and Pathway Plotting."""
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
    """Verify Phase 1 Definition of Done and export 4-panel ICML Fig. 3a diagnostic plots + tables."""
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
    p_comm = np.asarray(store["p_committor"][:])            # [N_anc]
    ncp_curr = np.asarray(store["n_core_pre_curr"][:])      # [N_anc, 2]
    ncp_fut = np.asarray(store["n_core_pre_fut"][:])        # [N_anc, M_sw, K, 2]
    dp_grid = np.asarray(store["dp_target"][:])             # [N_anc, G^3]
    fields_curr = np.asarray(store["fields_curr"][:])       # [N_anc, G^3, 8]
    split = np.asarray(store["split"][:])

    n_total = len(p_comm)
    n_trans = int(((p_comm >= 0.15) & (p_comm <= 0.85)).sum())
    n_liq = int((ncp_curr[:, 0] < 5.0).sum())
    n_bar = int(((ncp_curr[:, 0] >= 5.0) & (ncp_curr[:, 0] < 90.0)).sum())
    n_gro = int((ncp_curr[:, 0] >= 90.0).sum())

    # Assemble all trajectory points (t=0..K) for 2D free-energy / empirical path density -ln P(n_core, n_pre)
    curr_rep = np.broadcast_to(ncp_curr[:, None, None, :], (n_total, ncp_fut.shape[1], 1, 2))
    all_paths = np.concatenate([curr_rep, ncp_fut], axis=2)  # [N_anc, M_sw, K+1, 2]
    pts_all = all_paths.reshape(-1, 2)

    # Compute binned empirical -ln P(n_core, n_pre) and conditional mean <n_pre | n_core> along transition
    core_edges = np.linspace(0.0, 260.0, 56)
    pre_edges = np.linspace(0.0, 320.0, 60)
    hist2d, _, _ = np.histogram2d(pts_all[:, 0], pts_all[:, 1], bins=[core_edges, pre_edges])
    prob2d = hist2d / max(float(hist2d.sum()), 1.0)
    neg_ln_p = np.where(prob2d > 0, -np.log(np.maximum(prob2d, 1e-12)), np.nan)
    neg_ln_p = neg_ln_p - np.nanmin(neg_ln_p)

    # Ridge curve <n_pre>(n_core) demonstrating precursor shell growth before core growth
    ridge_x, ridge_y = [], []
    for bi in range(len(core_edges) - 1):
        c_lo, c_hi = core_edges[bi], core_edges[bi + 1]
        sel = (pts_all[:, 0] >= c_lo) & (pts_all[:, 0] < c_hi)
        if np.sum(sel) >= 20:
            ridge_x.append(0.5 * (c_lo + c_hi))
            ridge_y.append(float(np.mean(pts_all[sel, 1])))

    # Plot 4-panel ICML Phase 1 figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=160)

    # Panel A: Committor histogram p_hat_B in [0, 1]
    ax = axes[0, 0]
    ax.hist(p_comm, bins=20, range=(0.0, 1.0), color="#2b5c8f", edgecolor="white", alpha=0.9)
    ax.axvspan(0.15, 0.85, color="#f4a261", alpha=0.22, label=f"0.15 <= p_B <= 0.85 (N={n_trans})")
    ax.set_xlabel("Empirical Shooting Committor $\\hat{p}_B = N_{\\mathrm{cryst}} / M_{\\mathrm{sw}}$")
    ax.set_ylabel("Anchor Count")
    ax.set_title(f"(a) Committor Coverage (N={n_total}, Transition={n_trans})")
    ax.legend(loc="upper center", frameon=True)

    # Panel B: 2D Empirical Surface -ln P(n_core, n_pre) + Prestructured Pathway Ridge
    ax = axes[0, 1]
    mesh = ax.pcolormesh(core_edges, pre_edges, neg_ln_p.T, cmap="viridis_r", shading="auto")
    if ridge_x:
        ax.plot(ridge_x, ridge_y, color="#e63946", lw=2.4, label="Mean pathway $\\langle n_{\\mathrm{pre}} \\mid n_{\\mathrm{core}} \\rangle$")
    fig.colorbar(mesh, ax=ax, label="$-\\ln P(n_{\\mathrm{core}}, n_{\\mathrm{pre}})$ [shifted]")
    ax.set_xlabel("Crystalline Core Mass $n_{\\mathrm{core}}$")
    ax.set_ylabel("Prestructured Shell Mass $n_{\\mathrm{pre}}$")
    ax.set_title("(b) Two-Step Nucleation Pathway in $(n_{\\mathrm{core}}, n_{\\mathrm{pre}})$")
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Initial Anchor (n_core(0), n_pre(0)) colored by Shooting Committor p_hat_B
    ax = axes[1, 0]
    sc = ax.scatter(ncp_curr[:, 0], ncp_curr[:, 1], c=p_comm, cmap="coolwarm", s=22, alpha=0.88, vmin=0.0, vmax=1.0)
    fig.colorbar(sc, ax=ax, label="Shooting Committor $\\hat{p}_B$")
    ax.set_xlabel("Initial $n_{\\mathrm{core}}(0)$")
    ax.set_ylabel("Initial $n_{\\mathrm{pre}}(0)$")
    ax.set_title("(c) Isocommittor Stratification Across Anchors")

    # Panel D: Cell Dynamic Propensity DP^(m) vs Local Potential Energy u^(m)
    ax = axes[1, 1]
    u_flat = fields_curr[..., 1].reshape(-1)
    dp_flat = dp_grid.reshape(-1)
    sub = np.random.default_rng(0).choice(len(u_flat), size=min(4000, len(u_flat)), replace=False)
    ax.scatter(u_flat[sub], dp_flat[sub], s=6, alpha=0.30, color="#2a9d8f")
    ax.set_xlabel("Grid Cell Mean Pair Energy $u^{(m)}$ [$\\varepsilon$]")
    ax.set_ylabel("Isoconfigurational Propensity $DP^{(m)}$")
    ax.set_title("(d) Dynamic Propensity Arrest in Ordered / Prestructured Cells")

    fig.tight_layout()
    plot_path = plots_dir / "phase1_lj3d_diagnostics.png"
    fig.savefig(plot_path)
    plt.close(fig)

    # Prestructured bend check: slope d(n_pre)/d(n_core) in early regime [0, 30] vs late [100, 200]
    early_mask = (pts_all[:, 0] >= 2.0) & (pts_all[:, 0] <= 25.0)
    liq_mask = pts_all[:, 0] < 2.0
    pre_jump_early = float(np.mean(pts_all[early_mask, 1]) - np.mean(pts_all[liq_mask, 1])) if (early_mask.any() and liq_mask.any()) else 0.0

    summary_row = {
        "n_anchors": n_total,
        "n_train": int((split == 0).sum()),
        "n_test": int((split != 0).sum()),
        "n_atoms": meta.get("n_atoms", 2048),
        "swarm_size": int(ncp_fut.shape[1]),
        "future_steps": int(ncp_fut.shape[2]),
        "n_transition_015_085": n_trans,
        "n_liquid_ncore_lt_5": n_liq,
        "n_barrier_ncore_5_90": n_bar,
        "n_growth_ncore_ge_90": n_gro,
        "p_committor_min": float(p_comm.min()),
        "p_committor_median": float(np.median(p_comm)),
        "p_committor_max": float(p_comm.max()),
        "early_npre_gain_over_bulk_liquid": pre_jump_early,
        "dod_transition_ge_150_passed": bool(n_trans >= 150),
    }
    save_csv(tables_dir / "phase1_summary.csv", [summary_row])
    (tables_dir / "METRICS.md").write_text(
        "# Phase 1 3D LJ Swarm Dataset QC Metrics\n\n"
        "- `n_transition_015_085`: Count of anchors with $0.15 \\le \\hat{p}_B \\le 0.85$ (DoD target $\\ge 150$).\n"
        "- `early_npre_gain_over_bulk_liquid`: Excess prestructured shell mass $\\Delta n_{\\mathrm{pre}}$ for nascent embryos ($2 \\le n_{\\mathrm{core}} \\le 25$) relative to bulk liquid ($n_{\\mathrm{core}} < 2$).\n",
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
