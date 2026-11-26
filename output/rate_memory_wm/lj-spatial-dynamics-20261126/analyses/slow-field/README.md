# Autonomous trajectories of the six slow bottleneck coordinates

The model can generate sustained nuclei from a liquid launch. It places too many events early and overestimates the speed of both growth and shrinkage. From an observed structure at 40 or 80 LJ units, its short-range spatial and mass distributions improve on both persistence and forecasts paired with different liquids.

| Confirmed births | Native MD, 32 launches × 4 paths | Slow-field model, 32 launches × 16 paths |
|---|---:|---:|
| By 79.6 LJ units | 31/128 (24.2%) | 264/512 (51.6%) |
| By 119.6 LJ units | 90/128 (70.3%) | 400/512 (78.1%) |

The integrated Brier score is 0.1394. The unconditional cumulative training incidence gives 0.0947. The median effective core support at model onset is 172 voxels versus 106 in MD. Core mass is more diffuse, even though adjacent core maps stay correlated (0.903 in the model, 0.880 in MD). In intermediate nuclei, the median mass gained over two LJ units is 45.2 versus 15.5 in MD. The corresponding shrinkage magnitudes are 27.1 versus 7.7. The candidate fails the prespecified joint process checks.

[Full prospective comparison](../prospective-spatial-comparison/tables/cohorts.csv) · [Process and morphology checks](../prospective-spatial-comparison/tables/process_checks.csv)

## How much information survives the reduction

The transform retains six spatially varying coordinates on the 8³ grid. Their train-only time-lagged eigenvalues at 3.2 LJ units are 0.749, 0.580, 0.565, 0.517, 0.458 and 0.341. On the 32 primary test MD histories the separate readout, applied to each actual frame, recovers 22/22 native births through 119.6 with two false positives in the ten remaining parents. Mean within-parent core-mass correlation is 0.965 and MAE is 24.2. The mean matched onset error is 3.56 LJ units. At native birth the spatial mass correlation is 0.828, compared with −0.045 after translating the predicted map by half a box. The densest predicted 3³ cube captures 94.3% of the MD mass in MD's own densest cube. Readout smoothing alone increases effective support from 106 to 138 voxels.

The image fixes the leading time-lagged coordinate, the middle xy plane (z index 4), the first prospective launch and draw zero. Color limits are the first and 99th percentiles on a uniform sample of training frames. Both rows share the same coordinates and time axis. The leading coordinate matches at launch; subsequent fields develop in different locations on these two individual trajectories. The bottom row contains only fields generated from time zero.

[Fixed spatial slice, PNG](plots/slow-coordinate.png) · [PDF](plots/slow-coordinate.pdf) · [Readout error and false positives](technical/readout/heldout-summary.json) · [Slice coordinates and scale](technical/slice.json)

The 15-second movie follows the same fixed parent and draw from 0 to 119.6 LJ units. The maps project core mass along the same z axis in MD and in the decoded connected component of the free slow-field forecast. The lower graph follows both displayed branches through all 300 saved frames at their native 0.4-LJ-unit spacing. The maximum of the shared color scale, 17.824 atoms per projected column, matches the original training readout figure.

[MD and autonomous physical-field trajectories, MP4](plots/md-vs-slow-trajectory.mp4) · [Playback and timestamp verification](technical/movie.json)

## Forecasts conditioned on an already evolving structure

Each conditional path starts from one observed spatial bottleneck and runs freely for 12.8 LJ units. From time 80 the paired forecast has spatial energy score 0.493 against 0.917 after permuting liquids and 0.676 for native persistence. The corresponding mass CRPS values are 68.9, 255.7 and 107.7. From time 40 the paired, shuffled and persistence values are 0.176, 0.229 and 0.229 for spatial energy and 13.7, 32.6 and 23.6 for mass CRPS.

At time 80 there are 17 parent liquids with a native starting mass between 30 and 200. Sixteen actually grow and one shrinks in the following 12.8 LJ units. The forecast mean predicts growth in all 17. Its 16/17 sign accuracy equals the always-grow baseline. At time 40 all five qualifying examples grow.

[Conditional scores](../prospective-spatial-comparison/tables/conditional.csv) · [Growth and shrinkage counts](technical/conditional-signs.json) · [Frozen protocol](../../../../../experiments/lj_spatial_dynamics_20261126/SLOW_FIELD.md)
