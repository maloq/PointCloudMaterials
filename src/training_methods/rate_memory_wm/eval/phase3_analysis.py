"""Phase 3 Rate-Memory-Closure analysis: 4x7 modality-rate curves, critical rate R_crit, memory scaling, and baselines."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.runtime.config import save_csv, save_json
from src.runtime.paths import resolve_path


def _load_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def build_phase3_report(
    matrix_dir: str | Path,
    baselines_dir: str | Path,
    flagship_dir: str | Path | None = None,
    output_dir: str | Path = "output/rate_memory_wm/phase3_lj3d_multitemp_summary",
) -> dict[str, Any]:
    """Aggregate Phase 3 4x7 matrix + baselines + Matryoshka RFSQ into tables, METRICS.md, and 4-panel plots."""
    m_dir = resolve_path(matrix_dir)
    b_dir = resolve_path(baselines_dir)
    out = resolve_path(output_dir)
    plots_dir = out / "plots"
    tables_dir = out / "tables"
    tech_dir = out / "technical"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    tech_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for src_label, root in (("matrix", m_dir), ("baseline", b_dir)):
        an_dir = root / "analyses"
        if not an_dir.is_dir():
            continue
        for arm in sorted(an_dir.iterdir()):
            comp = arm / "technical" / "complete.json"
            if not comp.is_file():
                continue
            payload = json.loads(comp.read_text(encoding="utf-8"))
            row = dict(payload.get("summary_row", {}))
            row["group"] = src_label
            row["run_tag"] = arm.name
            rows.append(row)

    if flagship_dir:
        f_comp = resolve_path(flagship_dir) / "technical" / "complete.json"
        if f_comp.is_file():
            payload = json.loads(f_comp.read_text(encoding="utf-8"))
            row = dict(payload.get("summary_row", {}))
            row["group"] = "flagship_50ep"
            row["run_tag"] = resolve_path(flagship_dir).name
            rows.append(row)

    matryoshka_csv = b_dir / "analyses" / "bottleneck=rfsq_matryoshka" / "tables" / "matryoshka_rate_curve.csv"
    mat_rows = _load_csv_rows(matryoshka_csv)

    if rows:
        save_csv(tables_dir / "phase3_all_runs.csv", rows)

    (tables_dir / "METRICS.md").write_text(
        "# Phase 3 Multi-Temperature 3D LJ Rate-Memory-Closure Metrics\n\n"
        "- `rate_bits_per_node`: Bottleneck rate $R$ in bits/node ($D_{\\mathrm{KL}}/\\ln 2$ for VIB, empirical Shannon entropy $H(Z)$ for RFSQ).\n"
        "- `delta_i_comm_all_bits` / `delta_i_comm_pre_bits`: Held-out committor mutual information gain on all / crystal-free ($n_{\\mathrm{core}}\\le 5$) `test` anchors [bits].\n"
        "- `n_core_r2`, `n_pre_r2`, `dp_r2`: Frozen `train`-fitted probe $R^2$ on `test` anchors.\n"
        "- `latent_shooting_r2`: Autonomous generative shooting committor $R^2$ calibrated strictly on `train` rollout endpoints.\n"
        "- `transition_path_w2`: Empirical 2D Wasserstein-2 path distance in $(n_{\\mathrm{core}}, n_{\\mathrm{pre}})$.\n"
        "- `memory_kernel_norm`: Learned Mori-Zwanzig / Prony-S4D kernel $L_2$ norm $\\|K_\\theta\\|_{L_2}$.\n",
        encoding="utf-8",
    )

    # 4-panel Rate-Memory-Closure Phase Diagram
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=160)
    mod_colors = {"M1": "#64748b", "M2": "#0284c7", "M3": "#059669", "M4": "#dc2626"}
    mod_markers = {"M1": "s", "M2": "^", "M3": "d", "M4": "o"}

    matrix_rows = [r for r in rows if r.get("group") == "matrix"]
    base_rows = [r for r in rows if r.get("group") == "baseline"]

    def _series(mod: str, y_key: str) -> tuple[np.ndarray, np.ndarray]:
        sub = [r for r in matrix_rows if r.get("modality") == mod]
        pts = [(_to_float(r.get("rate_bits_per_node")), _to_float(r.get(y_key))) for r in sub]
        pts = [(x, y) for x, y in pts if np.isfinite(x) and np.isfinite(y)]
        pts.sort(key=lambda t: t[0])
        if not pts:
            return np.array([]), np.array([])
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    # Panel A: Rate-Distortion / Committor Information Gain vs R (log x-axis to resolve R_crit ~ 3.5 bits/node!)
    ax = axes[0, 0]
    for mod in ("M1", "M2", "M3", "M4"):
        xs, ys = _series(mod, "delta_i_comm_all_bits")
        if len(xs):
            ax.plot(xs, ys, f"{mod_markers[mod]}-", color=mod_colors[mod], lw=2.2, label=f"{mod} (VIB)")
    if mat_rows:
        mx = [_to_float(r.get("rate_bits_per_node")) for r in mat_rows]
        my = [_to_float(r.get("delta_i_comm_all_bits")) for r in mat_rows]
        ax.plot(mx, my, "*--", color="#7c3aed", lw=2.0, ms=9, label="M4 Matryoshka RFSQ")
    ax.set_xscale("log")
    ax.set_xlabel("Bottleneck Rate R [bits / grid node, log scale]")
    ax.set_ylabel("Committor Info Gain ΔI_comm [bits]")
    ax.set_title("(a) Rate-Information Curves Across Modalities M1–M4")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.3, loc="lower right")

    # Panel B: Committor R^2 Survival Under Compression (highlighting critical cliff R_crit!)
    ax = axes[0, 1]
    for mod in ("M1", "M2", "M3", "M4"):
        xs, ys = _series(mod, "committor_r2")
        if len(xs):
            ax.plot(xs, ys, f"{mod_markers[mod]}-", color=mod_colors[mod], lw=2.2, label=f"{mod} Committor R²")
    ax.set_xscale("log")
    ax.set_xlabel("Bottleneck Rate R [bits / grid node, log scale]")
    ax.set_ylabel("Out-of-Sample Committor R²")
    ax.set_title("(b) Committor Survival & Critical Rate Knee R_crit")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.3, loc="lower right")

    # Panel C: Mori-Zwanzig Memory Scaling ||K_theta||_L2 vs R (M4) + Path W2 (M4 vs Markovian M2)
    ax = axes[1, 0]
    xs_m, ys_m = _series("M4", "memory_kernel_norm")
    xs_w4, ys_w4 = _series("M4", "transition_path_w2")
    xs_w2, ys_w2 = _series("M2", "transition_path_w2")
    lines_c = []
    if len(xs_m):
        lines_c += ax.plot(xs_m, ys_m, "o-", color="#dc2626", lw=2.3, label="M4 ||K_θ||_L2 (Prony-S4D memory)")
    ax.set_xscale("log")
    ax.set_xlabel("Bottleneck Rate R [bits / grid node, log scale]")
    ax.set_ylabel("Mori-Zwanzig Memory Norm ||K_θ||_L2", color="#dc2626")
    ax2 = ax.twinx()
    if len(xs_w4):
        lines_c += ax2.plot(xs_w4, np.minimum(ys_w4, 9.0), "s--", color="#2563eb", lw=2.0, label="M4 2D Path W2 (with memory)")
    if len(xs_w2):
        lines_c += ax2.plot(xs_w2, np.minimum(ys_w2, 9.0), "^:", color="#0284c7", lw=1.7, alpha=0.85, label="M2 2D Path W2 (Markovian)")
    ax2.set_ylabel("2D Transition-Path W2 (lower is better)", color="#2563eb")
    ax.set_title("(c) Mori-Zwanzig Memory Compensation & Path W2 vs Rate")
    ax.grid(alpha=0.25, which="both")
    if lines_c:
        ax.legend(lines_c, [l.get_label() for l in lines_c], fontsize=8.0, loc="upper right")

    # Panel D: Matched ICML Baselines Bar Comparison (including RMWM M4 & Latent Shooting R^2!)
    ax = axes[1, 1]
    comp_rows = []
    m4_ref = [r for r in matrix_rows if r.get("modality") == "M4" and abs(_to_float(r.get("beta")) - 0.03) < 1e-6]
    if m4_ref:
        comp_rows.append(dict(m4_ref[0], run_tag="RMWM M4 (β=0.03)"))
    flag_ref = [r for r in rows if r.get("group") == "flagship_50ep"]
    if flag_ref:
        comp_rows.append(dict(flag_ref[0], run_tag="RMWM M4 (v4 50ep)"))
    order_b = ["variant=branch_jepa", "variant=det_jepa", "variant=beta_vae", "variant=spib", "variant=vamp_tae", "bottleneck=rfsq_matryoshka"]
    base_by_tag = {r.get("run_tag"): r for r in base_rows}
    for k_b in order_b:
        if k_b in base_by_tag:
            comp_rows.append(base_by_tag[k_b])
    labels = [
        r.get("run_tag", r.get("variant", "?"))
        .replace("variant=", "")
        .replace("bottleneck=rfsq_matryoshka", "rfsq_matryoshka")
        for r in comp_rows
    ]
    c_r2 = [_to_float(r.get("committor_r2")) for r in comp_rows]
    np_r2 = [_to_float(r.get("n_pre_r2")) for r in comp_rows]
    sh_r2 = [_to_float(r.get("latent_shooting_r2")) for r in comp_rows]
    x_pos = np.arange(len(labels))
    w = 0.26
    if len(labels):
        ax.bar(x_pos - w, np.nan_to_num(c_r2), width=w, label="Committor R²", color="#2563eb")
        ax.bar(x_pos, np.nan_to_num(np_r2), width=w, label="n_pre R²", color="#059669")
        ax.bar(x_pos + w, np.nan_to_num(sh_r2), width=w, label="Latent Shooting R²", color="#dc2626")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.3)
    ax.set_ylabel("Out-of-Sample Test R²")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("(d) Matched Multi-T 3D LJ Baseline Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left")

    fig.tight_layout()
    plot_path = plots_dir / "rate_memory_closure_phase3.png"
    fig.savefig(plot_path)
    plt.close(fig)

    summary = {
        "n_total_runs": len(rows),
        "n_matrix_runs": len(matrix_rows),
        "n_baseline_runs": len(base_rows),
        "n_matryoshka_stages": len(mat_rows),
        "plot_path": str(plot_path),
        "csv_path": str(tables_dir / "phase3_all_runs.csv"),
    }
    save_json(tech_dir / "phase3_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export Phase 3 Rate-Memory-Closure summary tables and plots.")
    parser.add_argument("--matrix-dir", default="output/rate_memory_wm/phase3_lj3d_multitemp_matrix")
    parser.add_argument("--baselines-dir", default="output/rate_memory_wm/phase3_lj3d_multitemp_baselines")
    parser.add_argument("--flagship-dir", default="output/rate_memory_wm/lj3d_multitemp_m4_vib_v4")
    parser.add_argument("--output-dir", default="output/rate_memory_wm/phase3_lj3d_multitemp_summary")
    args = parser.parse_args(argv)
    res = build_phase3_report(args.matrix_dir, args.baselines_dir, args.flagship_dir, args.output_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
