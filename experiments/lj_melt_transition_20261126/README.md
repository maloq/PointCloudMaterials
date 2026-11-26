# Can a frozen LJ representation support autonomous stochastic simulation?

Start from the [60-epoch M4 model](../lj_melt_duration_20261126/README.md) with the increased learning rate and original information penalty. Reuse the train/test shooting ancestry. Probe the native GLE on all 32 train launches by comparing its first step with and without the stochastic terms and encoding the same instantaneous launch geometry with the future-frame EMA weights. The four-branch train diagnostic gives the following means for the second degree-six channel.

| M4 launch | Same launch, EMA | Measured next frame, EMA | Deterministic GLE step | Stochastic GLE step |
| ---: | ---: | ---: | ---: | ---: |
| 0.0887 | 0.0461 | 0.0461 | 0.0878 | 2.5865 |

## Fixed latent and learned transition

Freeze the encoder and use its deterministic EMA code on instantaneous coordinates at launch and all future frames. Each frame's equivariant RMS is computed independently. The state contains 12 scalars and four orientational multiplets per node. Fit a time-homogeneous spatial autoregression by standardized least squares with ridge 0.001; each next channel uses the current and launch channels of the same degree and their six-neighbor periodic means. Orientational coefficients are shared across magnetic components, without intercept. For stochastic innovations sample an entire fitted residual field from train at each step, with an independent random periodic translation. The dynamics require only the launch latent and random stream. They use no explicit time, temperature, future coordinates or simulation labels. This is a replacement transition on a frozen representation, without the original GLE free-energy or fluctuation–dissipation constraint.

Fit 2,048 transitions from 32 train launches, eight branches per launch, eight native steps per branch. These launches come from eight independent parent liquids. Evaluate up to 12 steps on eight test launches from two different parents, with 32 branches. Hyperparameters and the finite fit were fixed before scoring. As an ablation, scale all original GLE noise standard deviations by 0.01043 from the ratio of the train first-step conditional variance of the chosen multiplet to the native thermal variance. Keep its original drift and memory.

At 4.8 LJ units the simulated-to-measured amplitude ratios are 74.33 for the native GLE, 1.43 with scaled noise and 0.977 for the learned transition. Their interval width ratios are 79.31, 1.60 and 1.05. The latent amplitude energy scores are 2.375, 0.0318 and 0.0126; holding the launch code gives 0.0225. A split-MD ensemble gives 0.0119. The spatial correlation of the learned ensemble mean with the measured ensemble mean is 0.489 versus 0.530 for persistence. The model recovers ensemble scale and improves its probability score while losing some spatial localization. A direct absolute-mass readout from simulated latents remains unreliable.

## Conditioning physical dynamics on the observed launch structure

The follow-up retains the same latent simulator and adds the measured local precursor field and the two component masses **at launch**. It learns a separate stochastic transition for their increments on the same train data. The instantaneous precursor field is computed directly from the available atomic geometry. Component masses use the producer's trailing-averaged geometry at launch. A recursive local field transition uses the simulated orientation amplitude, the evolving physical field, their launch values and neighbor means. Mass evolution uses square-root masses and spatial summaries. Joint field/mass residuals are resampled only from training. The encoder and latent transition remain frozen. This physically augmented simulator has additional inputs. It does not infer the current physical state from the latent alone.

The second fit followed inspection of the first fit's shooting results. Treat the repeated shooting comparison as exploratory. Separately evaluate all 64 complete nonoverlapping 12-step intervals in four long unseeded histories with their native 0.4 cadence. These four histories were previously visualized but are independent of both shooting-based fits. Each window supplies one observed continuation. Metrics with uncertainty across outcomes are available separately on the branched shooting set.

| Test at 4.8 LJ units | Physical-field ES, simulation / persistence | Spatial r, simulation / persistence | Median precursor-mass error, simulation / persistence |
| --- | ---: | ---: | ---: |
| Eight shooting starts | 0.090 / 0.139 | 0.696 / 0.768 | 50.2 / 34.7 |
| Four long liquids, 64 windows | 0.102 / 0.154 | 0.630 / 0.636 | 80.0 / 52.3 |

Lower energy scores show improved probabilistic forecasts of local order. Median cluster masses still favor persistence, as do the mass CRPS values at this horizon. These runs establish neither a birth-time predictor nor the spontaneous nucleation rate.

[Latent trajectories, MP4](../../output/rate_memory_wm/lj-transition-20261126/plots/trajectory.mp4) · [Physical maps and masses, PDF](../../output/rate_memory_wm/lj-transition-20261126/analyses/physical-transition/plots/physical-forecast.pdf) · [Latent scores](../../output/rate_memory_wm/lj-transition-20261126/tables/by-horizon.csv) · [Physical scores](../../output/rate_memory_wm/lj-transition-20261126/analyses/physical-transition/tables/summary.csv)

## Long-horizon birth check

In a subsequent retrospective birth check the physical simulator ran autonomously from frame zero of each of the four unseeded cold liquids for 199 increments, through 79.6 LJ units. It received no intervening MD frames. In cell 0 the MD onset was at 72.8, confirmed at 74.8. From that same launch, 114 of 128 stochastic paths crossed core mass 200 at least once, but none stayed above 200 for six successive frames. Two paths among the 384 simulations of the other three launches satisfied the mass-duration and net-growth conditions. The simulator cannot test the MD condition on overlap of atom IDs. Each parent has only one observed MD path, and the stopping rule right-censors the other liquids. This is a long-horizon extrapolation from eight-step training.

[Core mass through the full horizon](../../output/rate_memory_wm/lj-transition-20261126/analyses/birth-rollout/plots/birth.pdf) · [Per-liquid birth check](../../output/rate_memory_wm/lj-transition-20261126/analyses/birth-rollout/results.json)

## Reproduction

Use the pointnet-torch214 environment. Training and test caches on SCRATCH are separate and disposable. The final analytic solutions and innovation libraries are saved in the respective technical directories. The W&B tracking runs correspond to two distinct scientific fits. Checksums pin the parent encoder and MD files.

```bash
python -m src.training_methods.rate_memory_wm.melt_transition train-cache
python -m src.training_methods.rate_memory_wm.melt_transition fit
python -m src.training_methods.rate_memory_wm.melt_transition test-cache
python -m src.training_methods.rate_memory_wm.eval.melt_transition
python -m src.training_methods.rate_memory_wm.melt_physical_transition fit
python -m src.training_methods.rate_memory_wm.melt_physical_transition evaluate
python -m src.training_methods.rate_memory_wm.eval.melt_transition_figure
python -m src.training_methods.rate_memory_wm.eval.melt_birth_rollout
```

[Frozen latent recipe](../../configs/training/rmwm_lj3d_frozen_transition.yaml) · [Observable-state recipe](../../configs/training/rmwm_lj3d_physical_transition.yaml) · [Latent metrics](../../docs/metrics/lj_frozen_transition.md) · [Physical metrics](../../docs/metrics/lj_observed_transition.md)
