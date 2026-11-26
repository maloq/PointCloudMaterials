# Configuration Index

| Path | Purpose |
| --- | --- |
| `configs/machines/` | Machine-specific path roots (`STORE`, `OUTPUT`, `SCRATCH`, `MODELS`, `DATA`). |
| `configs/data/` | Trajectory storage relocation index (`trajectory_storage.json`) and active structural column maps. |
| `configs/datasets.json` | Saved simulation dataset path catalog (used by `src.runtime.paths.dataset_path`). |
| `configs/training/` | Templates for Lightning+Hydra SSL (`ssl_contrastive.yaml`, `ssl_temporal.yaml`), Pure-PyTorch training (`supervised.yaml`), and Rate-Memory World Model (`rmwm_toy.yaml`, `rmwm_lj3d.yaml`, `rmwm_eam_ni.yaml`, `rmwm_ala2.yaml`). |
| `configs/analysis/` | Config template for unified analysis (`default.yaml`). |
| `configs/ni_latent_sim/` | Active Ni workflow configs (`python -m src.research.ni.cli`). |
