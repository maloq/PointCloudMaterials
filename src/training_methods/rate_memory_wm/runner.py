"""End-to-end experiment runner, prediction-context ledger, and Phase 0/3 ablation sweeps for RMWM."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from src.runtime.config import expand_grid, load_config, save_csv, save_json
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from src.training_methods.core import Trainer, build_method

from .envs import build_swarm_dataloaders
from .eval import evaluate_autonomous_rollouts
from .method import RateMemoryWorldModelMethod
from .probes import fit_and_evaluate_probes


def _config_sha256(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_prediction_context(cfg: dict[str, Any], out_dir: Path, data_info: dict[str, Any]) -> Path:
    """Write immutable `technical/prediction-context.json` auditing condition-free encoder/predictor inputs."""
    rcfg = dict(cfg.get("rmwm", {}))
    modality = str(rcfg.get("modality", "M4")).upper()
    mem_len = int(rcfg.get("memory_len", 4 if modality == "M4" else 0))
    enc_kind = str(rcfg.get("encoder_kind", "toy")).lower()

    context = {
        "policy": "condition_free_20260925",
        "split_policy": "train_test_only_20261013",
        "config_sha256": _config_sha256(cfg),
        "encoder": {
            "kind": enc_kind,
            "geometry_only_constant_atom_channel": True,
            "species_or_material_inputs": [],
            "modality": modality,
            "phonon_smoothed_coords": modality in ("M2", "M3", "M4"),
            "auxiliary_observation_inputs": (
                ([] if modality == "M1" else (["cage_variance"] if modality == "M2" else ["cage_variance", "jvp_compliance"]))
                + (
                    ["causal_vel_speed", "vel_persistence", "vel_accel", "div_v", "curl_v_mag", "shear_strain_rate", "longitudinal_strain", "edge_directional_vel_4"]
                    if bool(rcfg.get("velocity_flow_features", False))
                    else []
                )
            ),
            "velocity_flow_features": bool(rcfg.get("velocity_flow_features", False)),
            "grid_size": 1 if enc_kind == "toy" else int(rcfg.get("grid_size", 6)),
            "d_s": int(rcfg.get("d_s", 8 if enc_kind == "toy" else 12)),
            "d_v": 0 if enc_kind == "toy" else int(rcfg.get("d_v", 2)),
            "l_degrees": [] if enc_kind == "toy" else list(rcfg.get("l_degrees", [4, 6])),
            "bottleneck": str(rcfg.get("bottleneck", "vib")),
        },
        "temporal_inputs": {
            "causal_history_frames_used": 1 + mem_len,
            "memory_len": mem_len,
            "memory_mode": str(rcfg.get("memory_mode", "prony_s4d" if mem_len > 0 else "none")),
            "explicit_time_or_age_features": [],
        },
        "external_conditions": {
            "temperature_fed_to_encoder": False,
            "temperature_fed_to_dynamics": False,
            "temperature_fed_to_probes": False,
            "simulation_age_fed_to_any_model": False,
            "external_inputs": [],
            "state_dependent_t_eff": bool(rcfg.get("state_dependent_t_eff", False)),
            "general_free_energy": bool(rcfg.get("general_free_energy", False)),
            "bistable_free_energy": bool(rcfg.get("bistable_free_energy", False)),
            "double_well_base": bool(rcfg.get("double_well_base", False)),
            "matched_shell_base": bool(rcfg.get("matched_shell_base", False)),
            "separable_fdt_stencil": bool(rcfg.get("separable_fdt_stencil", False)),
            "anisotropic_confine": bool(rcfg.get("anisotropic_confine", False)),
            "bounded_free_energy_inputs": bool(rcfg.get("bounded_free_energy_inputs", False)),
            "virial_weight": float(rcfg.get("virial_weight", 0.0)),
            "bath_context_source": (
                "condition_free_z_s0_quantiles_q25_q50_q75"
                if bool(rcfg.get("bath_quantile_pool", rcfg.get("bistable_free_energy", False) or rcfg.get("general_free_energy", False)))
                else ("condition_free_z_s0_pooled" if bool(rcfg.get("state_dependent_t_eff", False)) else "global_scalar_t_eff")
            ),
        },
        "training_only_teachers": {
            "ema_target_encoder": True,
            "physical_field_decoder_anchor": True,
            "sobolev_jvp_tangent_target": modality in ("M3", "M4") and float(rcfg.get("jvp_weight", 0.25)) > 0.0,
            "crystallization_or_committor_labels_in_training_loss": False,
        },
        "dataset_summary": {
            "n_total": data_info["n_total"],
            "n_train": data_info["n_train"],
            "n_test": data_info["n_test"],
            "metadata": {k: v for k, v in data_info.get("metadata", {}).items() if k != "ortho_matrix"},
        },
    }
    ctx_path = out_dir / "technical" / "prediction-context.json"
    save_json(ctx_path, context)
    return ctx_path


def _write_metrics_doc(tables_dir: Path) -> None:
    doc = """# Rate-Memory World Model Metrics

| Column | Definition |
| --- | --- |
| `rate_bits_per_node` | Bottleneck information rate per grid node in bits ($D_{\\mathrm{KL}}/\\ln 2$ for VIB; empirical code Shannon entropy $H(Z)$ for FSQ/RFSQ). |
| `delta_i_comm_all_bits` | Frozen-probe committor mutual-information gain $(\\mathcal{L}_{\\mathrm{CE}}(\\bar p_B, \\hat p_B) - \\mathcal{L}_{\\mathrm{CE}}(\\hat q(z_t), \\hat p_B))/\\ln 2$ on all `test` anchors [bits]. |
| `delta_i_comm_pre_bits` | Pre-nucleation committor information gain evaluated strictly on liquid `test` anchors ($n_{\\mathrm{core}} \\le n_{\\mathrm{cut}}$) [bits]. |
| `memory_recovered_info_bits` | Lozano-Duran memory ladder increment $\\max(0, I(Z_{t-L:t}; B) - I(Z_t; B))$ [bits]. |
| `n_core_r2`, `n_pre_r2`, `dp_r2` | Out-of-sample $R^2$ on `test` from frozen `train`-fitted readouts for core mass, prestructured shell mass, and dynamic propensity $DP$. |
| `latent_shooting_r2` | Out-of-sample $R^2$ of committor estimated via autonomous stochastic `NeuralGLE` rollouts from $z_0$ without atomistic MD. |
| `transition_path_w2` | 2D empirical Wasserstein-2 distance between autonomous World Model and ground-truth MD pathways in $(\\hat n_{\\mathrm{core}}, \\hat n_{\\mathrm{pre}})$. |
| `chapman_kolmogorov_error` | Root-mean-square latent semigroup consistency discrepancy between direct $2\\tau$ and chained $\\tau + \\tau$ rollouts. |
| `memory_kernel_norm` | $L_2$ norm $\\|K_\\theta\\|_{L_2}$ of learned Mori-Zwanzig / Prony-S4D memory couplings. |
"""
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "METRICS.md").write_text(doc, encoding="utf-8")


class _DeferredCloseTracker:
    """Forwards training logs and keeps tracker open so final evaluation summary updates the same run ID."""

    def __init__(self, inner):
        self.inner = inner

    def log(self, metrics: dict, step: int | None = None) -> None:
        self.inner.log(metrics, step=step)
        if step is not None and (step == 0 or (step + 1) % 5 == 0):
            loss_v = metrics.get("train/loss", float("nan"))
            rate_v = metrics.get("train/rate_bits", float("nan"))
            mem_v = metrics.get("train/mem_norm", float("nan"))
            print(f"[RMWM Epoch {step + 1:03d}] loss={loss_v:.4f} | rate_bits={rate_v:.3f} | mem_norm={mem_v:.4f}", flush=True)

    def summary(self, data: dict) -> None:
        self.inner.summary(data)

    def close(self) -> None:
        pass


def run_rmwm_experiment(
    cfg: dict[str, Any] | str | Path,
    *,
    arrays: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train Rate-Memory World Model on `train` (fixed budget, zero test peeking) and evaluate probes & rollouts on `test`."""
    c = load_config(cfg, resolve_tokens=True) if isinstance(cfg, (str, Path)) else deepcopy_dict(cfg)
    if c.get("seed") is not None:
        torch.manual_seed(int(c["seed"]))

    out = resolve_path(c.get("output_dir") or c.get("output") or "output/rate_memory_wm/default")
    tech_dir = out / "technical"
    tables_dir = out / "tables"
    tech_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    stable_run_id = str(c.get("run_id") or f"rmwm-{out.name}-{_config_sha256(c)[:8]}")
    c["run_id"] = stable_run_id
    save_json(tech_dir / "resolved_config.json", c)

    train_loader, test_loader, data_info = build_swarm_dataloaders(c.get("data", {}), arrays=arrays)
    write_prediction_context(c, out, data_info)

    method = build_method(c)
    assert isinstance(method, RateMemoryWorldModelMethod)
    raw_tracker = make_tracker(c, output_dir=tech_dir, name=out.name, run_id=stable_run_id)
    tracker = _DeferredCloseTracker(raw_tracker)
    opt = c.get("optim", {})
    trainer = Trainer(
        method,
        lr=float(opt.get("lr", 3e-4)),
        weight_decay=float(opt.get("weight_decay", 1e-4)),
        min_lr=float(opt.get("min_lr", 1e-5)),
        epochs=int(c.get("epochs", 40)),
        warmup_epochs=int(opt.get("warmup_epochs", 3)),
        grad_clip=float(opt.get("grad_clip", 1.0)),
        amp=bool(c.get("amp", False)),
        device=c.get("device"),
        output_dir=tech_dir,
        tracker=tracker,
    )

    # Fit train-only atomic auxiliary input normalizers (cage_var, JVP) BEFORE training!
    aux_norm_stats = method.fit_train_normalizers(train_loader, trainer.device)
    if aux_norm_stats:
        save_json(tech_dir / "train_aux_normalizer.json", aux_norm_stats)

    # Strict train/test protocol: fit on train_loader with val_loader=None (frozen checkpoint rule = final epoch `last.pt`)
    train_summary = trainer.fit(train_loader, val_loader=None, resume=c.get("resume"))

    # Evaluate test objective once on frozen final model
    test_eval_loss = trainer._run_epoch(test_loader, train=False)

    # Run frozen information probes & autonomous rollout diagnostics locally (no new W&B runs for probes per policy)
    eval_cfg = c.get("eval", {})
    run_probes = bool(eval_cfg.get("run_probes", True))
    run_rollouts = bool(eval_cfg.get("run_rollouts", True))

    probe_metrics: dict[str, Any] = {}
    ncp_state = None
    if run_probes:
        probe_metrics = fit_and_evaluate_probes(
            method,
            train_loader,
            test_loader,
            trainer.device,
            probe_epochs=int(eval_cfg.get("probe_epochs", 200)),
            lr=float(eval_cfg.get("probe_lr", 3e-3)),
            pre_core_cutoff=eval_cfg.get("pre_core_cutoff"),
            run_latent_shooting=bool(eval_cfg.get("run_latent_shooting", True)),
            shooting_branches=int(eval_cfg.get("shooting_branches", 64)),
            shooting_steps=int(eval_cfg.get("shooting_steps", 16)),
        )
        ncp_state = probe_metrics.pop("_ncp_probe_state", None)

        # Matryoshka RFSQ bonus: evaluate every quantization prefix depth k = 1..B from the single trained model!
        if hasattr(method.bottleneck, "num_stages"):
            matryoshka_curve = []
            for k_stage in range(1, int(method.bottleneck.num_stages) + 1):
                sub_p = fit_and_evaluate_probes(
                    method,
                    train_loader,
                    test_loader,
                    trainer.device,
                    probe_epochs=int(eval_cfg.get("probe_epochs", 150)),
                    run_latent_shooting=False,
                    active_stages=k_stage,
                )
                sub_p.pop("_ncp_probe_state", None)
                sub_p["active_stages"] = k_stage
                matryoshka_curve.append(sub_p)
            save_csv(tables_dir / "matryoshka_rate_curve.csv", matryoshka_curve)
            probe_metrics["matryoshka_curve"] = matryoshka_curve

        save_json(tech_dir / "probes.json", probe_metrics)

    rollout_metrics: dict[str, Any] = {}
    if run_rollouts:
        rollout_metrics = evaluate_autonomous_rollouts(
            method,
            test_loader,
            trainer.device,
            ncp_probe_state=ncp_state,
            long_horizon_steps=int(eval_cfg.get("long_horizon_steps", 100)),
            ck_lag=int(eval_cfg.get("ck_lag", 3)),
            rollout_swarm=int(eval_cfg.get("rollout_swarm", 8)),
        )
        save_json(tech_dir / "rollout_metrics.json", rollout_metrics)

    rcfg = c.get("rmwm", {})
    row = {
        "variant": rcfg.get("variant", "rmwm"),
        "modality": rcfg.get("modality", "M4"),
        "bottleneck": rcfg.get("bottleneck", "vib"),
        "beta": rcfg.get("beta", 0.05),
        "memory_len": method.memory_len,
        "memory_mode": method.dynamics.memory_mode,
        "train_loss": train_summary["last"].get("train/loss"),
        "test_loss": test_eval_loss.get("loss"),
        "rate_bits_per_node": probe_metrics.get("rate_bits_per_node", test_eval_loss.get("rate_bits")),
        "delta_i_comm_all_bits": probe_metrics.get("delta_i_comm_all_bits"),
        "delta_i_comm_pre_bits": probe_metrics.get("delta_i_comm_pre_bits"),
        "memory_recovered_info_bits": probe_metrics.get("memory_recovered_info_bits"),
        "committor_r2": probe_metrics.get("committor_r2"),
        "n_core_r2": probe_metrics.get("n_core_r2"),
        "n_pre_r2": probe_metrics.get("n_pre_r2"),
        "dp_r2": probe_metrics.get("dp_r2"),
        "latent_shooting_r2": probe_metrics.get("latent_shooting_r2"),
        "transition_path_w2": rollout_metrics.get("transition_path_w2"),
        "chapman_kolmogorov_error": rollout_metrics.get("chapman_kolmogorov_error"),
        "rollout_finite_fraction": rollout_metrics.get("rollout_finite_fraction"),
        "memory_kernel_norm": rollout_metrics.get("memory_kernel_norm", test_eval_loss.get("mem_norm")),
    }
    save_csv(tables_dir / "summary.csv", [row])
    _write_metrics_doc(tables_dir)

    final = {
        "output_dir": str(out),
        "train": train_summary,
        "test": test_eval_loss,
        "probes": {k: v for k, v in probe_metrics.items() if k != "matryoshka_curve"},
        "rollouts": rollout_metrics,
        "summary_row": row,
    }
    raw_tracker.summary({f"eval/{k}": v for k, v in row.items() if v is not None})
    raw_tracker.close()
    save_json(tech_dir / "complete.json", final)
    del method, trainer
    if torch.cuda.is_available():
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    return final


def run_rmwm_sweep(cfg_or_path: dict[str, Any] | str | Path) -> list[dict[str, Any]]:
    """Run a multi-run grid sweep reusing a single generated/loaded dataset in memory."""
    base_cfg = load_config(cfg_or_path, resolve_tokens=True) if isinstance(cfg_or_path, (str, Path)) else deepcopy_dict(cfg_or_path)
    out_root = resolve_path(base_cfg.get("output_dir") or base_cfg.get("output") or "output/rate_memory_wm/sweep")
    out_root.mkdir(parents=True, exist_ok=True)

    # Load or generate dataset once so all grid arms evaluate on the exact same train/test split!
    data_cfg = dict(base_cfg.get("data", {}))
    if data_cfg.get("swarm_path"):
        from .envs import load_swarm_dataset

        arrays, _ = load_swarm_dataset(data_cfg["swarm_path"])
    else:
        from .envs import generate_from_config

        arrays, _ = generate_from_config(data_cfg)

    runs = expand_grid(base_cfg)
    skip_completed = bool(base_cfg.get("skip_completed", True))
    rows = []
    results = []
    failures = []
    for idx, run_cfg in enumerate(runs):
        tag = run_cfg.get("run_tag", f"arm-{idx:02d}")
        arm_dir = out_root / "analyses" / tag
        run_cfg["output_dir"] = str(arm_dir)
        complete_file = arm_dir / "technical" / "complete.json"
        if skip_completed and complete_file.is_file():
            res = json.loads(complete_file.read_text(encoding="utf-8"))
            row = dict(res["summary_row"])
            row["run_tag"] = tag
            rows.append(row)
            results.append(res)
            print(f"[RMWM Sweep] Reusing completed arm {tag}", flush=True)
            continue
        try:
            res = run_rmwm_experiment(run_cfg, arrays=arrays)
            row = dict(res["summary_row"])
            row["run_tag"] = tag
            rows.append(row)
            results.append(res)
        except Exception as exc:
            import traceback

            fail_payload = {"run_tag": tag, "error": repr(exc), "traceback": traceback.format_exc()}
            save_json(arm_dir / "technical" / "failure.json", fail_payload)
            failures.append({"run_tag": tag, "error": repr(exc)})
            print(f"[RMWM Sweep] Arm {tag} FAILED ({exc!r}); wrote failure receipt and continuing.", flush=True)

        # Persist incremental sweep summary after every arm for autonomous queue visibility
        if rows:
            save_csv(out_root / "tables" / "sweep_summary.csv", rows)

    tables_dir = out_root / "tables"
    if rows:
        save_csv(tables_dir / "sweep_summary.csv", rows)
    _write_metrics_doc(tables_dir)
    save_json(
        out_root / "technical" / "sweep-complete.json",
        {"n_runs": len(rows), "n_failed": len(failures), "failures": failures, "rows": rows},
    )
    return results


def deepcopy_dict(d: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(d, default=str))
