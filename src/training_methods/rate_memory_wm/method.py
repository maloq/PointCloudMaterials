"""Rate-Memory World Model (and matched ICML ablation baselines) registered as a Pure-PyTorch TrainMethod."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn

from src.training_methods.core import TrainMethod, register_method

from .losses import sobolev_jvp_loss, trajectory_swarm_energy_loss
from .models import (
    BottleneckOutput,
    EquivariantGridEncoder3D,
    FieldDecoder,
    NeuralGLE,
    ToyMultiscaleEncoder,
    build_bottleneck,
)


def _flatten_latent(z_s: torch.Tensor, z_eq: torch.Tensor) -> torch.Tensor:
    """Flatten (z_s [..., M, d_s], z_eq [..., M, d_v, M_harm]) -> [..., M * (d_s + d_v * M_harm)]."""
    lead = z_s.shape[:-2]
    s_flat = z_s.reshape(*lead, -1)
    if z_eq.numel() == 0:
        return s_flat
    eq_flat = z_eq.reshape(*lead, -1)
    return torch.cat([s_flat, eq_flat], dim=-1)


@register_method("rate_memory_wm")
@register_method("rmwm")
class RateMemoryWorldModelMethod(TrainMethod):
    """Rate-Memory World Model with SO(3)-equivariant VIB/FSQ/RFSQ, Neural GLE + Prony-S4D memory,
    EMA anti-collapse target encoding, Joint Swarm alpha-Energy Score, and Sobolev JVP compliance.

    Also supports matched ICML baseline variants via `rmwm.variant`:
      - 'rmwm' (default): full Rate-Memory World Model
      - 'beta_vae': reconstructive beta-VAE + 1-step MSE (Variance-Causality Inversion baseline)
      - 'det_jepa': deterministic 1-branch JEPA (S=1, MSE, no stochastic swarm)
      - 'branch_jepa': non-conservative MLP ensemble predictor without -grad F_theta FDT structure
      - 'vamp_tae': time-lagged autoencoder / VAMP-2 spectral baseline
    """

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        rcfg = dict(cfg.get("rmwm", {}))
        self.cfg = cfg
        self.rcfg = rcfg

        self.variant = str(rcfg.get("variant", "rmwm")).strip().lower()
        self.modality = str(rcfg.get("modality", "M4")).strip().upper()
        self.encoder_kind = str(rcfg.get("encoder_kind", "toy")).strip().lower()  # 'toy' | 'grid3d'

        self.grid_size = 1 if self.encoder_kind == "toy" else int(rcfg.get("grid_size", 6))
        self.num_nodes = self.grid_size ** 3
        self.hidden_s = int(rcfg.get("hidden_s", 64 if self.encoder_kind == "toy" else 32))
        self.d_s = int(rcfg.get("d_s", 8 if self.encoder_kind == "toy" else 12))
        self.d_v = 0 if self.encoder_kind == "toy" else int(rcfg.get("d_v", 2))
        self.l_degrees = tuple(int(x) for x in rcfg.get("l_degrees", [4, 6])) if self.d_v > 0 else ()
        self.out_fields = int(rcfg.get("out_fields", 4 if self.encoder_kind == "toy" else 8))

        # Auxiliary per-frame input width determined by modality M1..M4
        obs_dim = int(rcfg.get("obs_dim", 52))
        jvp_dirs = int(rcfg.get("jvp_directions", 4))
        if self.modality == "M1":
            aux_dim = 0
        elif self.modality == "M2":
            aux_dim = obs_dim if self.encoder_kind == "toy" else 1
        else:  # M3 or M4
            aux_dim = (obs_dim + jvp_dirs) if self.encoder_kind == "toy" else (1 + jvp_dirs)

        if self.encoder_kind == "toy":
            self.encoder: nn.Module = ToyMultiscaleEncoder(
                in_dim=obs_dim,
                hidden_dim=int(rcfg.get("encoder_hidden", 128)),
                out_hidden_s=self.hidden_s,
                aux_dim=aux_dim,
            )
        else:
            normalize_aux = bool(rcfg.get("normalize_aux", bool(rcfg.get("state_dependent_t_eff", False))))
            self.encoder = EquivariantGridEncoder3D(
                grid_size=self.grid_size,
                box_length=float(rcfg.get("box_length", 8.12)),
                atom_in_dim=1 + aux_dim,
                hidden_s=self.hidden_s,
                d_v=self.d_v,
                l_degrees=self.l_degrees,
                num_gnn_layers=int(rcfg.get("num_gnn_layers", 2)),
                r_atom=float(rcfg.get("r_atom", 1.80)),
                r_grid=float(rcfg.get("r_grid", 2.80)),
                max_atom_neighbors=int(rcfg.get("max_atom_neighbors", 20)),
                max_grid_atoms=int(rcfg.get("max_grid_atoms", 48)),
                num_radial=int(rcfg.get("num_radial", 8)),
                normalize_aux=normalize_aux,
            )

        self.bottleneck = build_bottleneck(
            str(rcfg.get("bottleneck", "vib")),
            hidden_s=self.hidden_s,
            d_s=self.d_s,
            d_v=self.d_v,
            l_degrees=self.l_degrees,
            fsq_levels=rcfg.get("fsq_levels", [4, 4, 4]),
            rfsq_stages=int(rcfg.get("rfsq_stages", 4)),
            nested_dropout=bool(rcfg.get("nested_dropout", True)),
        )

        # Memory length defaults to 0 for M1/M2/M3 (and Markovian baselines spib/beta_vae/vamp_tae)
        is_markov_baseline = self.variant in ("spib", "beta_vae", "vamp_tae")
        default_mem_len = 0 if is_markov_baseline else (4 if self.modality == "M4" else 0)
        self.memory_len = int(rcfg.get("memory_len", default_mem_len))
        mem_mode = "none" if is_markov_baseline else str(rcfg.get("memory_mode", "prony_s4d" if self.memory_len > 0 else "none"))
        noise_scale = 0.0 if self.variant == "det_jepa" else float(rcfg.get("noise_scale", 1.0))
        self.state_dependent_t_eff = bool(rcfg.get("state_dependent_t_eff", False))
        self.bath_dim = int(rcfg.get("bath_dim", 16))

        self.dynamics = NeuralGLE(
            d_s=self.d_s,
            d_v=self.d_v,
            l_degrees=self.l_degrees,
            grid_size=self.grid_size,
            hidden_dim=int(rcfg.get("gle_hidden", 64)),
            num_shells=int(rcfg.get("num_shells", 2)),
            memory_mode=mem_mode,
            memory_len=self.memory_len,
            prony_modes=int(rcfg.get("prony_modes", max(1, self.memory_len))),
            noise_scale=noise_scale,
            state_dependent_t_eff=self.state_dependent_t_eff,
            bath_dim=self.bath_dim,
        )

        self.field_decoder = FieldDecoder(
            d_s=self.d_s,
            out_fields=self.out_fields,
            d_v=self.d_v,
            l_degrees=self.l_degrees,
            hidden_dim=int(rcfg.get("decoder_hidden", 64)),
        )

        # Optional heads for non-conservative baselines (beta_vae, vamp_tae, spib, branch_jepa/led)
        self.coord_decoder: nn.Module | None = None
        if self.variant in ("beta_vae", "vamp_tae") and self.encoder_kind == "toy":
            self.coord_decoder = nn.Sequential(
                nn.Linear(self.d_s, 128),
                nn.SiLU(),
                nn.Linear(128, obs_dim),
            )
        self.spib_lag_decoder: nn.Module | None = None
        if self.variant == "spib":
            self.spib_lag_decoder = FieldDecoder(
                d_s=self.d_s,
                out_fields=self.out_fields,
                d_v=self.d_v,
                l_degrees=self.l_degrees,
                hidden_dim=int(rcfg.get("decoder_hidden", 64)),
            )
        self.branch_mlp: nn.Module | None = None
        self.branch_conv: nn.Module | None = None
        if self.variant in ("branch_jepa", "led"):
            if self.encoder_kind == "grid3d":
                self.branch_conv = nn.Sequential(
                    nn.Conv3d(self.d_s + 8, 64, kernel_size=3, padding=1, padding_mode="circular"),
                    nn.SiLU(),
                    nn.Conv3d(64, self.d_s, kernel_size=3, padding=1, padding_mode="circular"),
                )
            else:
                self.branch_mlp = nn.Sequential(
                    nn.Linear(self.d_s + 8, 128),
                    nn.SiLU(),
                    nn.Linear(128, self.d_s),
                )

        # EMA target encoder + bottleneck (frozen, updated smoothly each training step)
        self.ema_tau = float(rcfg.get("ema_tau", 0.995))
        self.ema_encoder = deepcopy(self.encoder)
        self.ema_bottleneck = deepcopy(self.bottleneck)
        for p in self.ema_encoder.parameters():
            p.requires_grad_(False)
        for p in self.ema_bottleneck.parameters():
            p.requires_grad_(False)

        # Training rollout & loss schedule settings
        self.dt_macro = float(rcfg.get("dt_macro", 0.20))
        self.rollout_steps = int(rcfg.get("rollout_steps", 8))
        self.model_swarm_size = 1 if self.variant in ("det_jepa", "beta_vae", "vamp_tae", "spib") else int(rcfg.get("model_swarm_size", 12))
        self.md_subsample = int(rcfg.get("md_subsample", 16))
        self.ema_md_subsample = int(rcfg.get("ema_md_subsample", 4 if self.encoder_kind == "grid3d" else self.md_subsample))
        self.energy_alpha = float(rcfg.get("energy_alpha", 1.0))
        self.joint_weight = float(rcfg.get("joint_weight", 0.5))
        self.marginal_weight = float(rcfg.get("marginal_weight", 0.5))
        self.latent_es_weight = float(rcfg.get("latent_es_weight", 1.0))
        self.field_es_weight = float(rcfg.get("field_es_weight", 1.0))
        self.curr_field_weight = float(rcfg.get("curr_field_weight", 0.5))
        raw_jvp_w = float(rcfg.get("jvp_weight", 0.25 if self.modality in ("M3", "M4") else 0.0))
        self.jvp_weight = raw_jvp_w if self.modality in ("M3", "M4") else 0.0
        self.max_ema_encode_frames = int(rcfg.get("max_ema_encode_frames", 256))

        # Beta schedule (bits rate penalty)
        self.beta_target = float(rcfg.get("beta", 0.05))
        self.beta_warmup_start = int(rcfg.get("beta_warmup_start_steps", 20))
        self.beta_warmup_end = int(rcfg.get("beta_warmup_end_steps", 120))
        self.register_buffer("_step_count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def fit_train_normalizers(self, train_loader, device: torch.device) -> dict[str, Any]:
        """Fit atomic auxiliary input standardization strictly on `train` split (zero test leakage!)."""
        if not isinstance(self.encoder, EquivariantGridEncoder3D) or not self.encoder.normalize_aux or self.encoder.aux_dim <= 0:
            return {}
        d_aux = self.encoder.aux_dim
        sum_x = torch.zeros(d_aux, dtype=torch.float64, device=device)
        sum_x2 = torch.zeros(d_aux, dtype=torch.float64, device=device)
        count = 0
        for batch in train_loader:
            b_dev = {k: v.to(device) for k, v in batch.items()}
            _, aux, _ = self._select_frame_inputs(b_dev, frame_idx=-1)
            if aux is None:
                continue
            aux_t = self.encoder.transform_atom_aux(aux[..., :d_aux]).reshape(-1, d_aux).double()
            sum_x += aux_t.sum(dim=0)
            sum_x2 += aux_t.pow(2).sum(dim=0)
            count += int(aux_t.shape[0])
        if count == 0:
            return {}
        mean = (sum_x / float(count)).float()
        var = (sum_x2 / float(count) - mean.double().pow(2)).clamp_min(1e-8).float()
        std = torch.sqrt(var).clamp_min(1e-4)
        self.encoder.aux_mean.copy_(mean)
        self.encoder.aux_std.copy_(std)
        self.encoder.aux_fitted.fill_(True)
        if isinstance(self.ema_encoder, EquivariantGridEncoder3D):
            self.ema_encoder.aux_mean.copy_(mean)
            self.ema_encoder.aux_std.copy_(std)
            self.ema_encoder.aux_fitted.fill_(True)
        return {"aux_mean": mean.cpu().tolist(), "aux_std": std.cpu().tolist(), "n_atoms_fitted": count}

    @torch.no_grad()
    def _update_ema(self) -> None:
        tau = self.ema_tau
        for p_ema, p_on in zip(self.ema_encoder.parameters(), self.encoder.parameters()):
            p_ema.data.mul_(tau).add_(p_on.data, alpha=1.0 - tau)
        for p_ema, p_on in zip(self.ema_bottleneck.parameters(), self.bottleneck.parameters()):
            p_ema.data.mul_(tau).add_(p_on.data, alpha=1.0 - tau)

    def current_beta(self) -> float:
        step = int(self._step_count.item())
        if step <= self.beta_warmup_start:
            return 0.0
        if step >= self.beta_warmup_end:
            return self.beta_target
        frac = float(step - self.beta_warmup_start) / float(max(1, self.beta_warmup_end - self.beta_warmup_start))
        return self.beta_target * frac

    def _select_frame_inputs(
        self,
        batch: dict[str, torch.Tensor],
        frame_idx: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Extract (coords, atom_aux, box_length) for a given history frame index according to M1..M4."""
        use_bar = self.modality in ("M2", "M3", "M4") and "obs_bar_hist" in batch
        obs_seq = batch["obs_bar_hist"] if use_bar else batch["obs_hist"]
        coords = obs_seq[:, frame_idx].float()
        box = batch.get("box_length")

        if self.modality == "M1":
            return coords, None, box

        aux_parts = []
        if "cage_var_hist" in batch:
            aux_parts.append(batch["cage_var_hist"][:, frame_idx].float())
        if self.modality in ("M3", "M4") and "jvp_compliance" in batch:
            jvp_c = batch["jvp_compliance"].float()
            aux_parts.append(jvp_c)
        atom_aux = torch.cat(aux_parts, dim=-1) if aux_parts else None
        return coords, atom_aux, box

    def encode(
        self,
        coords: torch.Tensor,
        *,
        atom_aux: torch.Tensor | None = None,
        box_length: torch.Tensor | float | None = None,
        deterministic: bool = False,
        active_stages: int | None = None,
    ) -> BottleneckOutput:
        h_s, h_eq = self.encoder(coords, atom_aux=atom_aux, box_length=box_length)
        if active_stages is not None and hasattr(self.bottleneck, "num_stages"):
            return self.bottleneck(h_s, h_eq, deterministic=deterministic, active_stages=active_stages)
        return self.bottleneck(h_s, h_eq, deterministic=deterministic)

    @torch.no_grad()
    def encode_ema_targets(
        self,
        fut_coords: torch.Tensor,
        box_length: torch.Tensor | None = None,
        *,
        curr_raw_coords: torch.Tensor | None = None,
        curr_det_lat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode [B, M_sub, K, ...] future MD swarm frames into 5D grid latent `[B, M_sub, K, M_nodes, D_node]`
        (telescopically anchored at t=0 when `curr_raw_coords` and `curr_det_lat` are supplied so k->0 has zero domain shift!).
        """
        self.ema_encoder.eval()
        # Update EMA bottleneck's own affine-free standardization stats on instantaneous coordinate stream during training
        self.ema_bottleneck.train(self.training)
        b, m_sub, k_steps = fut_coords.shape[:3]
        rest = fut_coords.shape[3:]
        total = b * m_sub * k_steps
        flat_coords = fut_coords.reshape(total, *rest).float()

        if box_length is not None:
            box_rep = box_length.view(b, 1, 1, *box_length.shape[1:]).expand(b, m_sub, k_steps, *box_length.shape[1:]).reshape(total, *box_length.shape[1:])
        else:
            box_rep = None

        chunks = []
        chunk_sz = max(1, self.max_ema_encode_frames)
        for st in range(0, total, chunk_sz):
            ed = min(st + chunk_sz, total)
            bx = box_rep[st:ed] if box_rep is not None else None
            hs, heq = self.ema_encoder(flat_coords[st:ed], atom_aux=None, box_length=bx)
            bn = self.ema_bottleneck(hs, heq, deterministic=True)
            node_lat = torch.cat([bn.mu_s, bn.mu_eq.reshape(ed - st, self.num_nodes, -1)], dim=-1)
            chunks.append(node_lat)

        fut_lat = torch.cat(chunks, dim=0).view(b, m_sub, k_steps, self.num_nodes, -1)
        if curr_raw_coords is not None and curr_det_lat is not None:
            self.ema_bottleneck.eval()
            hs0, heq0 = self.ema_encoder(curr_raw_coords.float(), atom_aux=None, box_length=box_length)
            bn0_ema = self.ema_bottleneck(hs0, heq0, deterministic=True)
            z0_ema = torch.cat([bn0_ema.mu_s, bn0_ema.mu_eq.reshape(b, self.num_nodes, -1)], dim=-1)
            fut_lat = curr_det_lat[:, None, None] + (fut_lat - z0_ema[:, None, None])
        return fut_lat

    def rollout(
        self,
        z_s0: torch.Tensor,
        z_eq0: torch.Tensor,
        *,
        past_zs: list[torch.Tensor] | None = None,
        steps: int | None = None,
        swarm_size: int | None = None,
        stochastic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run S parallel stochastic trajectories of NeuralGLE from (z_s0, z_eq0).

        Returns:
            pred_lat_traj: [B, S, K, D_lat]
            pred_field_traj: [B, S, K, M_nodes, F_fields]
            pred_zs_traj: [B, S, K, M_nodes, d_s]
        """
        k_steps = int(steps or self.rollout_steps)
        s_sw = int(swarm_size or self.model_swarm_size)
        b = z_s0.shape[0]
        total_bs = b * s_sw

        cur_s = z_s0.unsqueeze(1).expand(b, s_sw, *z_s0.shape[1:]).reshape(total_bs, *z_s0.shape[1:]).contiguous()
        cur_eq = (
            z_eq0.unsqueeze(1).expand(b, s_sw, *z_eq0.shape[1:]).reshape(total_bs, *z_eq0.shape[1:]).contiguous()
            if z_eq0.numel() > 0
            else z_s0.new_zeros((total_bs, self.num_nodes, 0, 0))
        )

        # Infer condition-free NVT bath context ONCE from z_s0 (strictly held fixed across the rollout for exact FDT!)
        bath_ctx_b = self.dynamics.infer_bath_context(z_s0)
        bath_ctx = (
            bath_ctx_b.unsqueeze(1).expand(b, s_sw, -1).reshape(total_bs, -1).contiguous()
            if bath_ctx_b is not None
            else None
        )

        hist_expanded: list[torch.Tensor] = []
        if past_zs:
            for zp in past_zs:
                hist_expanded.append(
                    zp.unsqueeze(1).expand(b, s_sw, *zp.shape[1:]).reshape(total_bs, *zp.shape[1:]).contiguous()
                )
        mem_state = self.dynamics.init_memory_state(cur_s, hist_expanded, bath_ctx=bath_ctx, dt=self.dt_macro)
        rolling_hist = list(hist_expanded) + [cur_s]

        lat_list, field_list, zs_list = [], [], []
        for _ in range(k_steps):
            if self.variant in ("branch_jepa", "led") and (self.branch_conv is not None or self.branch_mlp is not None):
                noise = torch.randn((*cur_s.shape[:-1], 8), device=cur_s.device, dtype=cur_s.dtype) if stochastic else cur_s.new_zeros((*cur_s.shape[:-1], 8))
                if self.branch_conv is not None:
                    g = self.grid_size
                    inp_g = torch.cat([cur_s, noise], dim=-1).view(total_bs, g, g, g, self.d_s + 8).movedim(-1, 1)
                    ds = self.branch_conv(inp_g).movedim(1, -1).reshape(total_bs, self.num_nodes, self.d_s)
                    cur_s = cur_s + self.dt_macro * 3.0 * torch.tanh(ds / 3.0)
                else:
                    assert self.branch_mlp is not None
                    cur_s = cur_s + self.dt_macro * self.branch_mlp(torch.cat([cur_s, noise], dim=-1)).clamp(-15.0, 15.0)
            else:
                out_step = self.dynamics.step(
                    cur_s,
                    cur_eq,
                    hist_zs=rolling_hist[:-1] if rolling_hist else None,
                    mem_state=mem_state,
                    bath_ctx=bath_ctx,
                    dt=self.dt_macro,
                    stochastic=stochastic,
                )
                cur_s, cur_eq, mem_state = out_step.z_s, out_step.z_eq, out_step.mem_state
                if self.dynamics.memory_mode == "conv" and self.memory_len > 0:
                    rolling_hist.append(cur_s)
                    if len(rolling_hist) > self.memory_len + 1:
                        rolling_hist.pop(0)

            f_pred = self.field_decoder(cur_s, cur_eq)  # [B*S, M_nodes, F_fields]
            lat_list.append(_flatten_latent(cur_s, cur_eq).view(b, s_sw, -1))
            field_list.append(f_pred.view(b, s_sw, self.num_nodes, self.out_fields))
            zs_list.append(cur_s.view(b, s_sw, self.num_nodes, self.d_s))

        return (
            torch.stack(lat_list, dim=2),
            torch.stack(field_list, dim=2),
            torch.stack(zs_list, dim=2),
        )

    def step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        if self.training:
            if int(self._step_count.item()) > 0:
                self._update_ema()
            self._step_count.add_(1)

        coords_curr, aux_curr, box_len = self._select_frame_inputs(batch, frame_idx=-1)
        bn_curr = self.encode(coords_curr, atom_aux=aux_curr, box_length=box_len)
        beta_now = self.current_beta() if self.variant != "det_jepa" else 0.0

        # Encode causal history frames z_{t-L : t-1} under no_grad (memory kernels still receive full gradients!)
        past_zs: list[torch.Tensor] = []
        h_avail = batch["obs_hist"].shape[1]
        if self.memory_len > 0 and h_avail > 1:
            n_past = min(self.memory_len, h_avail - 1)
            with torch.no_grad():
                for idx in range(h_avail - 1 - n_past, h_avail - 1):
                    c_p, a_p, _ = self._select_frame_inputs(batch, frame_idx=idx)
                    bn_p = self.encode(c_p, atom_aux=a_p, box_length=box_len, deterministic=True)
                    past_zs.append(bn_p.mu_s.detach())

        # Baseline 1: Reconstructive beta-VAE + 1-step deterministic MSE (0D coords or 3D grid fields)
        if self.variant == "beta_vae":
            bath_curr = self.dynamics.infer_bath_context(bn_curr.z_s)
            if self.coord_decoder is not None:
                raw_curr = batch["obs_hist"][:, -1].float()
                recon = self.coord_decoder(bn_curr.z_s.squeeze(1))
                recon_loss = (recon - raw_curr).pow(2).mean()
                step1_out = self.dynamics.step(bn_curr.z_s, bn_curr.z_eq, bath_ctx=bath_curr, dt=self.dt_macro, stochastic=False)
                pred_next = self.coord_decoder(step1_out.z_s.squeeze(1))
                tgt_next = batch["obs_swarm_fut"][:, 0, 0].float()
            else:
                recon = self.field_decoder(bn_curr.z_s, bn_curr.z_eq)
                recon_loss = (recon - batch["fields_curr"].float()).pow(2).mean()
                step1_out = self.dynamics.step(bn_curr.z_s, bn_curr.z_eq, bath_ctx=bath_curr, dt=self.dt_macro, stochastic=False)
                pred_next = self.field_decoder(step1_out.z_s, step1_out.z_eq)
                tgt_next = batch["fields_swarm_fut"][:, :, 0].float().mean(dim=1)
            dyn_mse = (pred_next - tgt_next).pow(2).mean()
            total_loss = recon_loss + 0.5 * dyn_mse + beta_now * bn_curr.rate_bits_per_node
            return total_loss, {
                "loss": float(total_loss.detach()),
                "recon_loss": float(recon_loss.detach()),
                "dyn_mse": float(dyn_mse.detach()),
                "rate_bits": float(bn_curr.rate_bits_per_node.detach()),
                "beta": beta_now,
                "mem_norm": float(self.dynamics.memory_kernel_norm().detach()),
            }

        # Baseline 2: Time-lagged Autoencoder (TAE / VAMP-like lag reconstruction on 0D coords or 3D fields)
        if self.variant == "vamp_tae":
            if self.coord_decoder is not None:
                lag_idx = min(3, batch["obs_swarm_fut"].shape[2] - 1)
                tgt_lag = batch["obs_swarm_fut"][:, :, lag_idx].float().mean(dim=1)
                pred_lag = self.coord_decoder(bn_curr.z_s.squeeze(1))
            else:
                lag_idx = min(3, batch["fields_swarm_fut"].shape[2] - 1)
                tgt_lag = batch["fields_swarm_fut"][:, :, lag_idx].float().mean(dim=1)
                pred_lag = self.field_decoder(bn_curr.z_s, bn_curr.z_eq)
            tae_mse = (pred_lag - tgt_lag).pow(2).mean()
            tae_loss = tae_mse + beta_now * bn_curr.rate_bits_per_node
            return tae_loss, {
                "loss": float(tae_loss.detach()),
                "tae_mse": float(tae_mse.detach()),
                "rate_bits": float(bn_curr.rate_bits_per_node.detach()),
                "beta": beta_now,
                "mem_norm": 0.0,
            }

        # Baseline 3: SPIB (Markovian State Predictive Information Bottleneck: z_t -> future fields at lag Delta_t)
        if self.variant == "spib" and self.spib_lag_decoder is not None:
            lag_idx = min(int(self.rcfg.get("spib_lag", 3)), batch["fields_swarm_fut"].shape[2] - 1)
            curr_f_loss = (self.field_decoder(bn_curr.z_s, bn_curr.z_eq) - batch["fields_curr"].float()).pow(2).mean()
            pred_lag = self.spib_lag_decoder(bn_curr.z_s, bn_curr.z_eq)
            tgt_lag = batch["fields_swarm_fut"][:, :, lag_idx].float().mean(dim=1)
            lag_mse = (pred_lag - tgt_lag).pow(2).mean()
            total_loss = 0.25 * curr_f_loss + lag_mse + beta_now * bn_curr.rate_bits_per_node
            return total_loss, {
                "loss": float(total_loss.detach()),
                "curr_field_mse": float(curr_f_loss.detach()),
                "lag_mse": float(lag_mse.detach()),
                "rate_bits": float(bn_curr.rate_bits_per_node.detach()),
                "beta": beta_now,
                "mem_norm": 0.0,
            }

        # Main Rate-Memory World Model (plus det_jepa and branch_jepa ablations)
        fut_fields_all = batch["fields_swarm_fut"].float()
        m_avail, k_avail = fut_fields_all.shape[1], fut_fields_all.shape[2]
        k_use = min(self.rollout_steps, k_avail)
        m_use = min(self.md_subsample, m_avail)

        if m_use < m_avail and self.training:
            perm_m = torch.randperm(m_avail, device=fut_fields_all.device)[:m_use]
            tgt_fields = fut_fields_all[:, perm_m, :k_use]
        else:
            perm_m = torch.arange(m_use, device=fut_fields_all.device)
            tgt_fields = fut_fields_all[:, :m_use, :k_use]

        pred_lat_traj, pred_field_traj, _ = self.rollout(
            bn_curr.z_s,
            bn_curr.z_eq,
            past_zs=past_zs,
            steps=k_use,
            swarm_size=self.model_swarm_size,
            stochastic=(self.variant != "det_jepa"),
        )

        # 1. Present physical field anchor loss
        curr_f_pred = self.field_decoder(bn_curr.z_s, bn_curr.z_eq)
        curr_f_loss = (curr_f_pred - batch["fields_curr"].float()).pow(2).mean()

        # 2. Future Swarm Energy Score on physical anchor fields (fixes physical scale, blocks collapse!)
        field_es_loss, field_es_stats = trajectory_swarm_energy_loss(
            pred_field_traj,
            tgt_fields,
            alpha=self.energy_alpha,
            joint_weight=self.joint_weight,
            marginal_weight=self.marginal_weight,
        )

        # 3. Future Swarm Energy Score in affine-free EMA latent space (5D grid tensor for multiscale patch+hotspot ES!)
        lat_es_loss = pred_lat_traj.new_zeros(())
        if self.latent_es_weight > 0.0 and "obs_swarm_fut" in batch:
            m_ema = min(self.ema_md_subsample, len(perm_m))
            fut_coords = batch["obs_swarm_fut"][:, perm_m[:m_ema], :k_use]
            bsz = fut_coords.shape[0]
            curr_det_node = torch.cat(
                [bn_curr.mu_s.detach(), bn_curr.mu_eq.detach().reshape(bsz, self.num_nodes, -1)],
                dim=-1,
            )
            tgt_lat_traj = self.encode_ema_targets(
                fut_coords,
                box_length=box_len,
                curr_raw_coords=batch["obs_hist"][:, -1],
                curr_det_lat=curr_det_node,
            )
            # Reshape pred_lat_traj `[B, S, K, D_lat]` into 5D `[B, S, K, M_nodes, D_node]` matching `tgt_lat_traj`!
            s_dim_tot = self.num_nodes * self.d_s
            p_zs = pred_lat_traj[..., :s_dim_tot].view(bsz, self.model_swarm_size, k_use, self.num_nodes, self.d_s)
            p_zeq = pred_lat_traj[..., s_dim_tot:].view(bsz, self.model_swarm_size, k_use, self.num_nodes, -1)
            pred_lat_5d = torch.cat([p_zs, p_zeq], dim=-1)
            lat_es_loss, _ = trajectory_swarm_energy_loss(
                pred_lat_5d,
                tgt_lat_traj,
                alpha=self.energy_alpha,
                joint_weight=self.joint_weight,
                marginal_weight=self.marginal_weight,
            )

        # 4. Sobolev JVP directional tangent compliance regularization (M3 / M4)
        jvp_loss_val = pred_lat_traj.new_zeros(())
        jvp_corr_val = 0.0
        if self.jvp_weight > 0.0 and "jvp_tangent_dirs" in batch and "jvp_compliance" in batch:
            def _drift_of_coords(x_in: torch.Tensor) -> torch.Tensor:
                bn_x = self.encode(x_in, atom_aux=aux_curr, box_length=box_len, deterministic=True)
                b_ctx = self.dynamics.infer_bath_context(bn_x.mu_s)
                d_s, d_eq, _ = self.dynamics.conservative_drift(bn_x.mu_s, bn_x.mu_eq, bath_ctx=b_ctx, create_graph=True)
                return _flatten_latent(d_s, d_eq)

            jvp_loss_val, jvp_stats = sobolev_jvp_loss(
                _drift_of_coords,
                coords_curr,
                batch["jvp_tangent_dirs"],
                batch["jvp_compliance"],
            )
            jvp_corr_val = float(jvp_stats["jvp_corr"])

        # 5. Information Bottleneck Rate penalty (in bits per node)
        rate_bits = bn_curr.rate_bits_per_node
        rate_term = beta_now * rate_bits if isinstance(self.bottleneck, nn.Module) and hasattr(self.bottleneck, "proj_mu_s") else pred_lat_traj.new_zeros(())

        total_loss = (
            self.curr_field_weight * curr_f_loss
            + self.field_es_weight * field_es_loss
            + self.latent_es_weight * lat_es_loss
            + self.jvp_weight * jvp_loss_val
            + rate_term
        )

        mem_norm = self.dynamics.memory_kernel_norm()
        bath_curr = self.dynamics.infer_bath_context(bn_curr.mu_s.detach())
        t_eff_curr = self.dynamics.effective_temperature(bath_curr).detach()
        metrics = {
            "loss": float(total_loss.detach()),
            "field_es": float(field_es_loss.detach()),
            "latent_es": float(lat_es_loss.detach()),
            "curr_field_mse": float(curr_f_loss.detach()),
            "jvp_loss": float(jvp_loss_val.detach()),
            "jvp_corr": jvp_corr_val,
            "rate_bits": float(rate_bits.detach()),
            "beta": float(beta_now),
            "attract": float(field_es_stats.get("attract", 0.0)),
            "repel": float(field_es_stats.get("repel", 0.0)),
            "mem_norm": float(mem_norm.detach()),
            "t_eff": float(t_eff_curr.mean()),
        }
        if t_eff_curr.ndim > 0 and t_eff_curr.numel() > 1:
            metrics["t_eff_std"] = float(t_eff_curr.std(unbiased=False))
        return total_loss, metrics
