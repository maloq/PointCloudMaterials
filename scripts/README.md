# Maintained Commands

Run from the repository root in conda `pointnet-torch214`:

```bash
conda activate pointnet-torch214
python scripts/project.py check
python scripts/run.py --config CONFIG --dry-run
```

## Runtime & Launch (`src/runtime/`)

| Command | Purpose |
| --- | --- |
| `python scripts/project.py doctor` | Inspect machine paths, core packages, CUDA availability and LAMMPS path. |
| `python scripts/project.py paths` | Print resolved storage roots (`STORE`, `OUTPUT`, `SCRATCH`, `MODELS`, `DATA`). |
| `python scripts/project.py check` | Run Ruff lint + compile all `.py` files + parse all `.json`/`.yaml` configs. |
| `python scripts/run.py --config CONFIG [--backend local\|slurm] [--dry-run] [--no-wait]` | Expand config/grid and run jobs via pluggable runtime backends. |

## Training (`src/training_methods/`)

| Command | Purpose |
| --- | --- |
| `python -m src.training_methods.ssl.train --config-name ssl_contrastive ...` | Hydra + PyTorch Lightning Contrastive SSL (`VICReg` / `VISReg` / `SwAV` / `FactorVAE`). |
| `python -m src.training_methods.ssl.train --config-name ssl_temporal ...` | Hydra + PyTorch Lightning Temporal SSL on `(B, T, N, 3)` trajectory sequences. |
| `python -m src.training_methods --config configs/training/supervised.yaml` | Extensible Pure-PyTorch trainer (`supervised`, `forecast`, `bcr`, `reconstruction`, `rate_memory_wm`). |
| `python -m src.training_methods.rate_memory_wm [generate\|train\|sweep] --config configs/training/rmwm_toy.yaml` | Rate-Memory World Model: swarm data generation, SO(3) VIB/FSQ/RFSQ + NeuralGLE training, frozen probes & rollouts. |

## Analysis & Plotting (`src/analysis/`)

| Command | Purpose |
| --- | --- |
| `python -m src.analysis --config configs/analysis/default.yaml` | Run configured analysis steps (`latent_stats`, `equivariance`, `clustering`, `probing`, `projections`). |
| `python scripts/plot_experiment_summary.py --input SUMMARY.json --output OUT.png` | Plot metric bars across runs from a summary JSON. |
| `python scripts/plot_grouped_metric_csv.py --input TABLE.csv --output OUT.png --group-col G --metric-col M` | Plot grouped mean +/- std bars from a CSV table. |

## Active Ni Workflows (`src/research/ni/`)

| Command | Purpose |
| --- | --- |
| `python -m src.research.ni.cli STAGE --config CONFIG` | Unified CLI for `kinetic`, `spatial`, `latent_flow`, `validation`, `ordering`, `preordering`. |
