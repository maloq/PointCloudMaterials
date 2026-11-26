# Active Ni code: unified architecture (`src/research/ni`)

All active Ni trajectory, representation, spatial-context, validation, ordering, and
pre-ordering conditional-fidelity workflows live in a single package:
`src/research/ni/`, invoked through one CLI:

```bash
python -m src.research.ni.cli STAGE --config CONFIG [--name NAME] [--lane LANE]
```

Historical packages (`ni_kinetic_latent`, `ni_spatial_scales`, `ni_latent_flow`,
`ni_ordering_flow`) remain in Git history and frozen run bundles; their active logic
is consolidated here without legacy CLI shims or birth-evaluation stages.

## Supported workflows and configs

| Workflow (`config['workflow']` or auto-detected) | Recipe under `configs/ni_latent_sim/` | Main responsibility |
| --- | --- | --- |
| `kinetic` | `kinetic_latent_20261015.json` | Native 244-dim normalization, PCA/LinearVAMP/VAE/VAMP/Hybrid/Shuffle encoders, MDN dynamics, native trajectory evaluation. |
| `spatial` | `spatial_scales_20261015.json` | Multi-radius (8/12/20 Å) complete-ball context collection/assembly, 331-input hybrid training, source-paired comparison. |
| `latent_flow` | `flow_20261018.json` | Frozen or SelfTICA/FMRC representations, `BlockFlow` and `MemoryMDN` predictors, native + all-path validity evaluation. |
| `validation` | `validation_20261018.json` | Expanded cohort, `MeasurementSupport`, convergence/gridpoint `diagnostics`, method-native `kinetics`, cohort-split comparisons. |
| `ordering` | `ordering_20261019.json` | Extended observed history (`HistoryEncoder`), joint `BlockFlow`, optional dense teacher value/JVP supervision, rare-entry & response evaluations. |
| `preordering` | `preordering_20261023.json` | Conditional pre-ordered-liquid occupancy, memory, dwell, continuous-order autocorrelation, and verdicts on frozen generators (no birth probes). |

## Package layout and clean responsibilities

```mermaid
flowchart TD
    CFG[config.py: DEFAULTS, resolve, WindowSpec, MeasurementSpec] --> DATA[data/: sources, normalization, annotations, bank]
    CFG --> MODELS[models/: support, representations, predictors, forecast]
    DATA --> TRAIN[train/: objectives, engine]
    MODELS --> TRAIN
    TRAIN --> EVAL[eval/: statistics, metrics, report, trajectory, kinetics, preordering]
    DATA --> EVAL
    EVAL --> WF[workflows.py: declarative Tasks & dispatch]
    WF --> CLI[cli.py -> experiment_runner.queue]
```

- **`config.py`**: single source of truth for all defaults (`DEFAULTS`), `resolve()` (merges defaults and expands compact `treatments × model_seeds` recipes), `WindowSpec`, `MeasurementSpec`, and artifact helpers. Zero hardcoded experiment constants remain in model, training, or evaluation code.
- **`data/`**: `sources.py` (periodic neighbor ball/shell measurements), `normalization.py` (`fit_asinh`, `transform`, `inverse`, `group_weights`), `annotations.py` (PTM annotation), `bank.py` (native, spatial, expansion/flow, ordering, and dense teacher banks).
- **`models/`**: `support.py` (unified `bounds`, `MeasurementSupport`, `validity_metrics`), `representations.py` (`LinearVAMP`, `Representation`, `ConditionalMeasurementFlow`, SelfTICA/FMRC losses), `predictors.py` (`AttentionBlock`, `LatentLayer`, `HistoryEncoder`, `BlockFlow`, `MemoryMDN`), `forecast.py` (`ForecastModel`, `build_model`).
- **`train/`**: `objectives.py` (linear covariance fit + stage losses + JVP teacher loss) and `engine.py` (fixed-budget multi-stage trainer with `transition`/`sequence`/`replacement` sampling, real microbatch gradient accumulation, EMA, checkpoint/RNG resume, and W&B tracking).
- **`eval/`**: `statistics.py` (whole-source bootstrap, `Ancestors`, unified `compare_tables`), `metrics.py` (proper path scores, ordering/dwell, phase probe, batch validity), `report.py` (isolated Matplotlib plotting & Markdown reports), `trajectory.py`, `kinetics.py`, `preordering.py`.
- **`workflows.py` & `cli.py`**: declarative `Task` graphs (with `compare` as a first-class task) running on the shared `src/experiment_runner/queue.py`.
