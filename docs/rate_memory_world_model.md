# Rate-Memory World Model (`rate_memory_wm`)

[Unseeded melt forecasts and matched information penalties](../experiments/lj_melt_forecast_20261126/README.md).

[Longer LJ training and precursor localization](../experiments/lj_melt_duration_20261126/README.md).

[Autonomous LJ latent and physical trajectories](../experiments/lj_melt_transition_20261126/README.md).

[Unseeded LJ birth with long trajectories, finite-site dynamics and learned pair forces](../experiments/lj_melt_birth_dynamics_20261126/README.md).

[Prospective simulations from unseeded melts, independent size transfer and nucleus fate](../experiments/lj_spatial_dynamics_20261126/README.md).

Unified Pure-PyTorch training method and multi-domain swarm dataset pipeline implementing the **Rate–Memory–Closure** architecture across analytical multiscale SDEs, 3D Lennard-Jones nucleation, metallic LAMMPS trajectories (EAM-Ni / Al), and biomolecular hydration-shell transitions.

## Architecture Overview (`src/training_methods/rate_memory_wm/`)

| Module | Responsibility |
| --- | --- |
| `models/harmonics.py` | Pole-free Cartesian real spherical harmonics $Y_{lm}(\hat r)$ ($l \in \{4, 6\}$, surviving centrosymmetric FCC/BCC averaging), radial Bessel basis, and JVP-smooth periodic displacements. |
| `models/grid_encoder.py` | `ToyMultiscaleEncoder` (0D) and `EquivariantGridEncoder3D` (geometry-only constant atom channel + optional M2/M3 residual aux, periodic $G^3$ Eulerian grid with smooth cosine window $w_{im}$). |
| `models/bottleneck.py` | `EquivariantVIB` (affine-free channel standardization + isotropic multiplet noise $\mathcal{N}(\mu_{\mathrm{eq}}, \sigma_{\mathrm{eq}}^2 I_{2l+1})$), `EquivariantFSQ`, and `MatryoshkaRFSQ` (ordered nested dropout for single-run bit-rate curves). |
| `models/neural_gle.py` | `NeuralGLE` with strictly $SO(3)$-invariant Ginzburg-Landau free energy $F_\theta(z)$ over cubic shells, positive mobility $M_\theta > 0$, FDT thermal noise, and `none` / `conv` / `prony_s4d` (2nd-FDT auxiliary exponential modes) memory. |
| `models/field_decoder.py` | Pointwise `FieldDecoder` predicting physical cell observables $[\rho^{(m)}, u^{(m)}, g_1^{(m)}\dots g_6^{(m)}]$ to anchor physical units and block $\beta$-collapse. |
| `losses/` | Joint + marginal trajectory Two-Sample $\alpha$-Energy Score (`swarm_energy.py`) on EMA latents and decoded fields, plus directional tangent response regularization (`sobolev_jvp.py`). |
| `envs/` | Unified Swarm Schema (`schema.py`: Zarr / HDF5 / NPZ, strict `train`/`test` split), `toy_multiscale.py` (Phase 0), `order_params.py` + `lj3d.py` (Phase 1), and `adapters.py` (LAMMPS / EAM-Ni dumps and Ala2 hydration shell). |
| `probes/` & `eval/` | Frozen `train`-fitted committor probes ($\Delta I_{\mathrm{comm}}^{\mathrm{all}}$, $\Delta I_{\mathrm{comm}}^{\mathrm{pre}}$, Lozano-Durán memory ladder), $(n_{\mathrm{core}}, n_{\mathrm{pre}})$ & $DP$ $R^2$, **Latent Shooting**, 2D path $W_2$, and Chapman-Kolmogorov error. |

## Policy Compliance

- **Prediction-context policy**: `NeuralGLE`, encoders, bottlenecks, and frozen probes receive **zero** temperature, simulation-age, or explicit time inputs; `technical/prediction-context.json` is written automatically before every training run.
- **Train/test-only split**: `build_swarm_dataloaders` maps all non-train roles to `test`, fits field normalizers strictly on `train`, trains for the declared fixed epoch budget without test-based early stopping or checkpoint selection, and fits frozen probes strictly on `train`.
- **Tracking**: `configs/training/rmwm_*.yaml` log scientific runs to `teshbek/PointCloudMaterials` (W&B online + local JSONL); frozen diagnostic probes and rollout sweeps stay local.

## Usage (`uv` environment)

```bash
# 1. Verify repository lint & config schemas
.venv/bin/python scripts/project.py check

# 2. Generate a standalone Swarm Zarr dataset (toy_multiscale | lj3d | lammps | ala2)
.venv/bin/python -m src.training_methods.rate_memory_wm generate --config configs/training/rmwm_toy.yaml

# 3. Train & evaluate via unified training_methods CLI (or scripts/run.py --config ...)
.venv/bin/python -m src.training_methods --config configs/training/rmwm_toy.yaml
.venv/bin/python -m src.training_methods --config configs/training/rmwm_lj3d.yaml
.venv/bin/python -m src.training_methods --config configs/training/rmwm_eam_ni.yaml
.venv/bin/python -m src.training_methods --config configs/training/rmwm_ala2.yaml
```
