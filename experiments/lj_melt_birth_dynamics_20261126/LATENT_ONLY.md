# Can the frozen LJ bottleneck alone reproduce long-time core growth?

A stochastic model evolves six global coordinates derived from the original frozen EMA bottleneck. Each projected frame contains only the mean, standard deviation and upper-tail mean of rotationally invariant latent channels across the 512 voxels. The projection, transition library and its Gaussian innovations are learned from 32 independent unseeded parents at native cadence. The six PCs retain 92.15% of the standardized training variance. The simulation starts with a single measured latent state and has no access to future frames, physical order, masses, temperature or simulation age. A separate train-only readout estimates mass after each latent trajectory has been generated.

On 16 previously untouched confirmation parents at 119.6 LJ units, 11 MD trajectories reached six consecutive saved frames above 200 equivalent atoms with positive endpoint growth. The bottleneck readout applied to encoded MD frames found all 11 and gave one false positive. Its pooled mass error was 59.5 atoms and its Pearson correlation with measured mass was 0.786. This test tracks a mass condition. Atom identity and spatial connectivity are absent from the six coordinates.

The 128 autonomous replicas per parent crossed that condition in 1,310 of 2,048 cases (64.0%). The measured frequency was 68.75% and the time-matched training frequency was 59.38%. The final parent-wise Brier score was 0.222 against 0.224 for that unconditional training frequency. The time-averaged Brier score was worse (0.111 versus 0.084) because the simulated mass crossings often appeared early. The historical four-parent cohort at 79.6 LJ units yielded 39.8% in simulation and 2/4 in MD. It was treated as exploratory.

[Protocol](../../configs/training/rmwm_lj3d_latent_only.yaml) · [Figure](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/latent-only/plots/autonomous-bottleneck.png) · [Cohort metrics](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/latent-only/tables/cohorts.csv) · [Metric definitions](../../docs/metrics/lj_latent_only.md) · [Training and evaluation summary](https://wandb.ai/teshbek/PointCloudMaterials/runs/lj-birth-latent-only-20261126-pc6)

## Reproduction

Run with the project environment on a CUDA worker. The fit uses a single fixed training pass and a fixed W&B ID. The forecast writes independent draws using each parent’s predeclared seed.

```bash
module=src.training_methods.rate_memory_wm.melt_latent_only
for shard in train-00 train-01 train-02 train-03 confirm-00 confirm-01 historical; do
    python -m "$module" encode --shard "$shard"
done
python -m "$module" fit
for shard in confirm-00 confirm-01 historical; do
    python -m "$module" forecast --shard "$shard"
done
python -m "$module" report
```
