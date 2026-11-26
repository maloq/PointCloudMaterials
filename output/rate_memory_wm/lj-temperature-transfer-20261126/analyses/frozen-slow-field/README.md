# Does a frozen spatial latent encode the thermostat intervention?

The same 32 held-out 2,048-atom melts started Langevin production at T* = 0.50, 0.55 and 0.60. All three assignments used byte-identical launch states including coordinates, velocities and smoothed positions. Independent stochastic continuations followed each switch. The 0.55 reference and the frozen model forecasts at time zero precede this experiment. The estimand is the response after a thermostat switch from a liquid prepared at T* = 0.78.

A delayed observation supplies information about the individual melt. After time 40, matching the spatial code to the correct native continuation gives a lower integrated Brier score than reassigning it to other melts at each bath setting. The forecast still produces earlier births and smaller average final cores. The single MD continuation per observed structure gives a wide interval for the cold–hot contrast.

## Shared starting geometry

Each series compares the same 16 stored slow-field draws per parent with four native MD draws per parent. Both counts in each cell give cumulative confirmed births by 79.6 and 119.6 LJ units. Median confirmation includes event-free paths through administrative censoring. Fair Brier is averaged over all 300 frames with equal weight. Smaller scores are better.

| T* | MD counts | z counts | Median time MD / z | Matched / foreign Brier | Foreign − matched [parent 95% CI] |
|---|---|---|---|---|---|
| 0.50 | 32/128, 93/128 | 264/512, 400/512 | 99.2 / 78.0 | 0.1233 / 0.1276 | 0.0043 [-0.0022, 0.0113] |
| 0.55 | 31/128, 90/128 | 264/512, 400/512 | 97.2 / 78.0 | 0.1308 / 0.1269 | -0.0038 [-0.0087, 0.0012] |
| 0.60 | 13/128, 54/128 | 264/512, 400/512 | unreached / 78.0 | 0.1590 / 0.1559 | -0.0032 [-0.0068, 0.0007] |

At +79.6, the cold-minus-hot native incidence contrast is 14.8 pp [95% CI 7.0, 23.4]. The model gives 0.0 pp [95% CI 0.0, 0.0].

At +119.6, the cold-minus-hot native incidence contrast is 30.5 pp [95% CI 18.0, 43.0]. The model gives 0.0 pp [95% CI 0.0, 0.0].


## After observing a structure at 40 LJ units

Each of the 32 primary MD continuations supplies one real structure at time 40 and its own subsequent outcome. For each structure 16 free simulated futures use the original weights, with identical random seeds across the three temperature assignments. Counts below now use +12.8 and +79.6 LJ units. The six-frame criterion is restarted at the observation in both arms. The protocol keeps every parent regardless of its pre-40 history. All 32 primary trajectories at each temperature were still event-free at the observation time.

| T* | MD counts | z counts | Median lead MD / z | Matched / foreign Brier | Foreign − matched [parent 95% CI] |
|---|---|---|---|---|---|
| 0.50 | 0/32, 20/32 | 34/512, 381/512 | 65.2 / 50.0 | 0.1356 / 0.1883 | 0.0526 [0.0132, 0.0957] |
| 0.55 | 0/32, 22/32 | 23/512, 365/512 | 56.0 / 55.6 | 0.0971 / 0.1647 | 0.0676 [0.0288, 0.1055] |
| 0.60 | 0/32, 16/32 | 10/512, 335/512 | 78.8 / 60.8 | 0.1079 / 0.1424 | 0.0345 [0.0061, 0.0736] |

At +12.8, the cold-minus-hot native incidence contrast is 0.0 pp [95% CI 0.0, 0.0]. The model gives 4.7 pp [95% CI -1.0, 11.3].

At +79.6, the cold-minus-hot native incidence contrast is 12.5 pp [95% CI -9.4, 34.4]. The model gives 9.0 pp [95% CI 3.5, 14.5].

### Core mass from time 40

All 32 melts at each temperature qualify for the event-free subset. Values in atom equivalents are the mean instantaneous core mass of the largest component, the fair ensemble CRPS against the matching MD path, and absolute error for holding observed mass fixed. Each launch receives equal weight. The event-free subset uses only information observed by 40. Its birth counts again use +12.8 and +79.6.

| T* | Population | Parents | MD births | z births | Lead | MD mass | z mass | z CRPS | Hold initial mass |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| 0.50 | All | 32 | 0/32, 20/32 | 34/512, 381/512 | +12.8 | 44.4 | 73.4 | 20.3 | 25.4 |
| 0.50 | All | 32 | 0/32, 20/32 | 34/512, 381/512 | +79.6 | 498.8 | 420.1 | 233.4 | 478.8 |
| 0.55 | All | 32 | 0/32, 22/32 | 23/512, 365/512 | +12.8 | 39.2 | 58.7 | 13.7 | 23.6 |
| 0.55 | All | 32 | 0/32, 22/32 | 23/512, 365/512 | +79.6 | 682.9 | 394.8 | 334.1 | 667.2 |
| 0.60 | All | 32 | 0/32, 16/32 | 10/512, 335/512 | +12.8 | 17.7 | 43.1 | 11.6 | 9.9 |
| 0.60 | All | 32 | 0/32, 16/32 | 10/512, 335/512 | +79.6 | 536.3 | 346.7 | 312.0 | 528.2 |

## Inputs and interpretation

At zero the encoder sees the same instantaneous noisy positions and fixed box at each temperature. The deterministic EMA bottleneck produces 16 spatial invariants on an 8³ grid. A time-lagged transform fitted on the 224 training melts retains six local coordinates. Slow-state dynamics and the readout were fitted on the same original 0.55 training cohort. Its free spatial transition conditions on its own fields, past state and pooled moments. Velocities, simulation age, applied temperature and physical order parameters are absent from the model input. A separately trained local readout supplies physical fields after generation. The equal forecast at time zero follows exactly from reusing the same 512 paths. Differences after a new observation at 40 enter through the changed atomic geometry.

Native birth requires six consecutive frames with soft core mass strictly above 200, net growth and at least half overlap of neighboring frames' atom IDs. The model applies the same mass and growth tests to a face-connected periodic voxel component and uses voxel occupancy overlap. Confirmation occurs on frame six. Estimated forecast mass and event times therefore include both readout and dynamical error. The empirical median is the first time the cumulative incidence reaches 50%. Event-free curves are administratively censored at the last observed time.

At time zero all four MD futures contribute to each parent target. Conditioning on the observed primary branch at 40 leaves only its own future as the evaluation target. The same 32 parent IDs are paired across thermostat assignments. Temperatures have independent native noises. Bootstrap intervals resample whole parent identities 5,000 times. Matched/foreign compares all off-diagonal pairs within the same temperature and horizon. The fair mass CRPS subtracts half the mean absolute difference between distinct forecast draws from the mean absolute error to MD. The native mass persistence score uses the instantaneous observed mass at 40. The full JSON includes one-sided parent permutations, endpoint Brier scores, restricted mean event-free time, event-free subgroup kinetics, and paired inference for mass persistence.

The archived 0.55 short forecasts offer an implementation check at time 40. Every one of the 512 onset frames or censored outcomes through +12.8 agrees with the historical export. Minor device rounding gives mean absolute differences of 0.004–0.008 atom equivalents between archived and recomputed trajectories across shards.

[Incidence PNG](plots/incidence.png) · [Incidence PDF](plots/incidence.pdf) · [Landmark outcomes CSV](tables/landmark-outcomes.csv) · [Metric definitions](tables/METRICS.md) · [Full numerical summary](technical/summary.json) · [Per-parent onset frames](technical/parent-events.npz) · [Frozen protocol](technical/frozen.yaml) · [Verified restart and forecast fingerprints](technical/source-freeze.json) · [Observed inputs](technical/inputs.json) · [0.55 prefix audit](technical/t055-prefix-audit.json)

Generate forecasts via `python -m src.training_methods.rate_memory_wm.eval.temperature_slow_field --temperature t050 --shard test-00` for each registered temperature and shard. Run `python -m src.training_methods.rate_memory_wm.eval.temperature_slow_scores` to reproduce the tables and figure.
