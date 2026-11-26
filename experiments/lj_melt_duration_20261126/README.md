# Does longer training preserve local LJ precursor order and improve forecasts?

Fork the same 20-epoch M4 checkpoint (320 updates) into three continuations of 40 epochs each. Inherit the model, EMA, Adam moments, step counters and CPU/GPU random generator states. The original cosine schedule has reached its floor. Keep that floor at 0.00001 in the duration-only comparison. Two matched continuations use 0.0001, one with the original information penalty of 0.03 and one with 0.003. Each arm uses a flat learning rate after the fork. The fixed endpoint is epoch 60 and update 960 in every arm. Compare all endpoints, without selection or early stopping.

The data and tensor inputs follow the [original shooting study](../lj_melt_forecast_20261126/README.md). The 32 training launches have eight parent melts. The eight test launches have two other parents. Four independently prepared long trajectories supply the localization evaluation. No new trajectories, labels or explicit time or temperature covariates enter the encoder or the world model. The three continuations have distinct online training run IDs. The parent checkpoint and earlier test releases remain frozen.

Reuse the original forecast energy score over all twelve horizons, the measured information rate and the core-mass readout. Compare the separate [layer metrics](../../docs/metrics/lj_prestructure_layers.md) on the original four long trajectories. Report early-window spatial correlations for the observed frames and the tracked-weight localization check. Per-parent and per-liquid outputs remain visible in the run directories. Pair comparisons on identical frames and sources. The study is conditional on one initial fit.

For a direct check of precursor forecasting, use the saved MD precursor mass at 2.4 and 4.8 LJ units. Fit a separate ridge probe from the current M4 features (spatial mean and maximum of scalar channels and orientational norms) to each horizon's median mass across the 32 MD branches. The world model stays frozen. Fix the standardized-feature ridge penalty at 1 as in the layer diagnostics. Fit separate probes for h, μ and one posterior sample. Compare mean absolute error against persisting the measured launch mass and predicting the median of the 32 training launch targets at the respective horizon. Report all eight test launches, two parents and both horizons. This probe has no access to future observations at inference.

[Continuation plan](../../configs/training/rmwm_lj3d_melt_continuation.yaml) · [Result directory](../../output/rate_memory_wm/lj-melt-duration-20261126/)

## Findings

| Checkpoint | Launch bits/node | Early map correlation, h / μ / one z | Twelve-horizon field energy score |
| --- | ---: | ---: | ---: |
| Parent, epoch 20 | 7.62 | 0.455 / 0.418 / 0.011 | 0.70656 |
| Epoch 60, original final rate | 8.03 | 0.457 / 0.409 / 0.010 | 0.70566 |
| Epoch 60, tenfold learning rate | 8.66 | 0.636 / 0.564 / 0.013 | 0.70685 |
| Epoch 60, tenfold learning rate and one-tenth penalty | 10.77 | 0.632 / 0.559 / 0.015 | 0.70824 |

At the original penalty and higher learning rate, a single degree-six orientational magnitude in the posterior mean reached a spatial correlation of 0.556, up from 0.211. Its multichannel correlation increased on all four liquids. The correlation of consecutive map changes rose from 0.198 to 0.303. The top 52 readout nodes captured 37.6% of the traced precursor weight after the continuation compared with 32.0% before it. One stochastic sample remained near the random-ranking reference of 10.16%.

The physical-field ensemble score changed by less than 0.002 across the parent-to-child comparisons. The per-parent results show small changes in either direction at the higher rate and original penalty. At 4.8 LJ time units the frozen forecast from launch h reduced mean absolute error in the future median precursor mass from 83.8 to 63.5, 51.2 and 41.5 equivalent atoms in the three continuations. Persisting the measured launch precursor mass gave 34.7. The original world-model rollout plus scalar ridge core-mass readout continued to give unphysical nucleus sizes.

[Endpoint and parent tables](../../output/rate_memory_wm/lj-melt-duration-20261126/analyses/duration/tables/) · [Forecast and localization plot](../../output/rate_memory_wm/lj-melt-duration-20261126/analyses/duration/plots/duration.pdf) · [Single-channel slices at the higher rate and original penalty](../../output/rate_memory_wm/lj-melt-duration-20261126/larger-step/analyses/prestructure-layers/plots/channels.pdf)

### Paired trajectories at held-out launch 38

The [animation](../../output/rate_memory_wm/lj-melt-duration-20261126/larger-step/analyses/paired-trajectory/plots/trajectory.mp4) and [three stills](../../output/rate_memory_wm/lj-melt-duration-20261126/larger-step/analyses/paired-trajectory/plots/snapshots.pdf) show the actual atoms, the encoded MD trajectory and an autonomous latent trajectory of the higher-rate β = 0.03 model. Display branch 0 of each stochastic process and the previously fixed XY slice (z-index 4). Color atoms in that slab by instantaneous Lechner–Dellago q̄₆. Both latent panels show the magnitude of the same train-selected degree-six channel, second multiplicity. Both start at the M4 launch posterior mean. Later MD frames use the deterministic EMA encoding of the archived instantaneous coordinates, matching the training target. Dynamics receive only the launch state and its causal memory. An individual MD branch and model sample have independent noise.

Both latent maps use one logarithmic scale over all times. Its limits span the three 1st–99th percentile intervals fitted on the 32 train launches, their first MD branches and their first forecast branches. The physical atom color scale uses train launch coordinates. Time zero and all 12 native futures are shown. The final four futures extend beyond the eight-step training horizon. On this single slice, mean channel magnitude at 0.4 LJ time is 0.0427 for encoded MD and 2.678 for the forecast. At 4.8 the respective values are 0.0415 and 3.291.

Reproduce the numerical replay on an NVIDIA L40S using `python -m src.training_methods.rate_memory_wm.eval.melt_movie --study output/rate_memory_wm/lj-melt-duration-20261126/larger-step`. The producer verifies the checkpoint hash, common initial map and three published scalar-channel slices of each branch. The underlying atom positions, order values, time series, unclipped maps, channel identity, train limits and seed are retained under the analysis's `technical/` directory.

## Reproduction

Use the pointnet-torch214 environment and the registered LJ collections. For a fresh execution choose a new output directory and tracking identities. The frozen input manifest identifies the shooting data, replay for the long trajectories, tracked atom IDs, parent checkpoint, optimizer and RNG audit. Training and both held-out evaluations use the same commands across the three arms.

```bash
root=output/rate_memory_wm/lj-melt-duration-20261126
python -m src.training_methods.rate_memory_wm.melt_continuation freeze
for arm in floor larger-step weaker-penalty; do
    beta=0.03
    if [ "$arm" = weaker-penalty ]; then beta=0.003; fi
    python -m src.training_methods.rate_memory_wm.melt_study fit --config "$root/$arm/technical/beta-$beta.json"
    python -m src.training_methods.rate_memory_wm.melt_continuation audit --arm "$arm"
    python -m src.training_methods.rate_memory_wm.eval.melt_forecast evaluate --config "$root/$arm/technical/study.json" --beta "$beta"
    for mode in m4 ema report; do
        python -m src.training_methods.rate_memory_wm.eval.melt_layers "$mode" --config "$root/$arm/technical/layers.json"
    done
    python -m src.training_methods.rate_memory_wm.eval.melt_duration precursor --arm "$arm"
done
python -m src.training_methods.rate_memory_wm.eval.melt_duration precursor --arm parent
python -m src.training_methods.rate_memory_wm.eval.melt_duration report
```
