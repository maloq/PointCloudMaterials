# Can a frozen model reproduce the temperature dependence of LJ nucleation?

The intervention changes the production bath of the same 32 independent unseeded test melts. At each bath, four native MD trajectories and four trajectories of each learned atomic interaction start at identical positions and velocities and use independent Langevin noise. The kinetic preparation is shared. The endpoint is a first sustained and growing core, with continuity checked by adjacent atom IDs. The generator saves observations every 0.4 LJ time units, including trajectories censored at 119.6. The training tables and all model weights are frozen. No temperature covariate enters an encoder or a learned force law. For both atomic simulators the physical bath sets the amplitude of noise in the integrator. The fixed-bath control reuses each parent's original 0.55 forecast even when true MD is quenched to 0.50 or 0.60. [Frozen contrasts](PROTOCOL.md) · [Archived spectral ensemble size](ARCHIVE-NOTE.md)

The two field models initialize from an encoding of instantaneous positions and receive no bath setting. At time zero their forecast distributions are identical across temperatures by construction. The second slow-field experiment initializes independently at time 40 from the primary MD branch of each parent under each bath. It tests whether structural changes during exposure let the frozen state dynamics adapt. Its outcomes come only from the true continuation of the observed branch. Native masses sum soft core weights in the largest ordered component. The field models estimate these masses with the frozen spatial readout. [Post-exposure inference protocol](../../configs/analysis/lj_temperature_slow_field_20261126.yaml)

## Findings

Across 128 continuations per temperature the MD confirmation counts by 119.6 were 93, 90 and 54 at 0.50, 0.55 and 0.60. The total-force fit yielded 104, 102 and 65. The coordinate-only fit yielded 99, 94 and 61. All predeclared atomic process checks passed at each new bath. The force and coordinate fits reproduced the 30.5 percentage-point cold–warm contrast to within 0.0 and 0.8 percentage points in this sample. The matched parent-bootstrap intervals for their contrast errors span roughly ±20 percentage points. A common liquid at time zero gave the slow latent transition identical forecasts at every bath. Initializing instead with a true structure at 40 gave a 9.0-point difference in model incidence between cold and warm launches, with excess early births. [Full results, scores and trajectories](../../output/rate_memory_wm/lj-temperature-transfer-20261126/README.md) · [Temperature and restart data](../../docs/simulations/lj_temperature_transfer_20261126.md)

## Reproduction

From the repository root, use the pointnet-torch214 environment. Reuse the original 0.55 releases and their 32 prospective parents. The new native and learned configurations record independent seed streams and fitted-interaction SHA-256 identifiers. The evaluation exports CSVs with frozen definitions and calculation hashes. [Native MD protocol](../../configs/simulation/lj3d_temperature_transfer_20261126.yaml) · [Atomic transfer protocol](../../configs/analysis/lj_atomistic_temperature_transfer_20261126.yaml)

```bash
python -m src.training_methods.rate_memory_wm.eval.temperature_response
python -m src.training_methods.rate_memory_wm.eval.temperature_kinetic
python -m src.training_methods.rate_memory_wm.eval.temperature_paths_figure
python -m src.training_methods.rate_memory_wm.eval.temperature_slow_scores
```

For one new melt supply its actual periodic box side and float32 positions and velocities, plus initial smoothed positions for measuring the mass at launch. The thermal setting only changes the Langevin noise. Supply separate seeds for independent paths. This example loads the coordinate-trained interaction.

```bash
python -m src.training_methods.rate_memory_wm.envs.learned_melt \
    --restart my-melt.npz --box 12.776331005104224 \
    --model configs/training/lj3d_coordinate_match_20261126.yaml \
    --temperature 0.60 --frames 299 --seed 48391 --output warm-trajectory.h5
```
