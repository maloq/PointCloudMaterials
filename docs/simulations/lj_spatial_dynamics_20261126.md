# Matched native LJ melt trajectories for prospective spatial forecasts

| Registry collection | Parent liquids | Independent native MD trajectories per parent | Purpose |
| --- | ---: | ---: | --- |
| `lj3d-spatial-dynamics-20261126` | 64 training, 32 test | 1 training, 4 test | Estimate variation among futures launched from the same 2,048-atom melt |
| `lj3d-spatial-transfer-n4000-20261126` | 16 test | 2 test | Transfer to 4,000 atoms at the same density with a larger periodic box |

For the spatial model study, only the 32 training parents from the earlier fixed-horizon release and the 64 new training parents are eligible to supply training histories. Earlier held-out or confirmation parents keep their testing roles. Every new parent has a distinct preparation stream. The 2,048-atom test parents were declared prospectively. Each system size has its own release, restart lineage and archive. [Earlier fixed-horizon release](lj_birth_fixed_20261126.md)

The native simulator uses monatomic shifted Lennard–Jones forces in a periodic cubic cell at density 0.982, a reduced production temperature of 0.55, a Langevin damping coefficient of 0.50 and cutoff of 2.50. Fully unpinned melt preparation and five observation macros precede frame zero. Each run advances 29,900 steps with integration timestep 0.004 and saves 300 frames, one every 0.4 LJ time units, through 119.6. All parents and draws run through the fixed horizon. [2,048-atom plan](../../configs/simulation/lj3d_spatial_dynamics_20261126.yaml) · [4,000-atom plan](../../configs/simulation/lj3d_spatial_transfer_n4000_20261126.yaml)

Every primary history is at `<shard>/history.h5`. For 2,048 atoms there are eight training and four test shards with eight liquids per shard. The transfer collection has four test shards with four liquids each. In both cases `<shard>/launch_state.npz` holds full-precision float32 positions, velocities and smoothed positions plus exact atom IDs, native step and CUDA RNG state. Separate native continuations at `replicates/<shard>/draw-NN/history.h5` start from those same physical arrays and sample independent thermostat noise. The primary continuation counts as draw zero. Parent identity consists of the collection, primary shard and zero-based cell. Draws from one parent are dependent observations.

Each HDF5 file stores instantaneous and trailing-mean float16 coordinates, the fixed atom IDs, the exact step timeline and the box length. The per-atom `q4_bar`, `q6_bar`, `w_core`, `w_pre`, cluster labels, membership and soft masses were computed from full-precision coordinates. Each run retains its final float32 positions, velocities and RNG state. Each primary restart replay checks every frame at storage precision and the terminal positions, velocities and RNG bitwise on the same GPU. The release verifier compares all new initial coordinates to previous native parent and shooting histories, checks each replicate's ancestry and schema, and verifies that the first propagated frame differs for every sibling. It does not select trajectories on event outcomes.

The existing native MD event criterion uses the largest connected component's soft core mass above 200, increasing from the first to last of six successive saved frames, with at least half of the smaller membership preserved between each adjacent pair by atom ID. A `complete.json` event identifies the first qualifying cell in the batch. Per-parent event times must be calculated from each cell's stored trajectory and the same criterion.

The registry entries `lj3d-total-force-matched-20261126` and `lj3d-total-force-matched-n4000-20261126` refer to model trajectories descended from the test launches. These collections have separate learned-force and native ancestry records. A second pair of descendants, `lj3d-coordinate-matched-20261126` and `lj3d-coordinate-matched-n4000-20261126`, fits the radial potential against short symmetric NVE position trajectories from training geometries.

## Reproduction

Use the pointnet-torch214 environment and a fresh simulation output directory. The frozen plan defines preparation seeds, test draw IDs and native thermostat streams. The code below uses the 2,048-atom archive layout.

```bash
plan=configs/simulation/lj3d_spatial_dynamics_20261126.yaml
python -m src.training_methods.rate_memory_wm.envs.melt_cohort freeze --config "$plan"
python -m src.training_methods.rate_memory_wm.envs.unseeded --config "$collection/recipes/test-00.json"
python -m src.training_methods.rate_memory_wm.envs.melt_cohort restart --config "$plan" --shard test-00
python -m src.training_methods.rate_memory_wm.envs.melt_replicates --config "$plan" --shard test-00 --draw 1
python -m src.training_methods.rate_memory_wm.envs.melt_replica_release --config "$plan"
```

Repeat the primary production and restart commands for every declared shard, and the replicate command for every declared test draw, before running the release verifier. It writes the collection manifest with parent identities, launch/restart checksums, integration and storage contracts, and the SHA-256 of every history. Raw data and frozen sources are archived together on WORK in `archives/lj-spatial-20261126/`.

## Verified archives

The lj3d-spatial-dynamics-20261126 native release contains 96 distinct parents and 192 trajectories. Its manifest SHA-256 is `8cc3c971bcfeec8cb6bb27b56df77f7565c06fae20e19be3648bb23723199dd4`. The 2,048-atom archive SHA-256 is `2e7245616e397fdfb16da79774b1bc64481757390a6b7e78ab2e22dbdc25ff5c`. The archive passed a complete byte comparison to SCRATCH and SHA-256 reread on WORK.

The larger-box native release contains 16 new parents and 32 trajectories. Its manifest SHA-256 is `901fed8e4076f9fe1344c1dbe2511a8a3045a3b349f91c95e6a59f6d8824eeb3`. Its verified archive SHA-256 is `394d5a9d4317469eb0434fadf5275e06426192b704b8287f57dc20adf2951998`.

## Fate of a spontaneous nucleus

A separate prospective collection follows 32 additional unseeded 2,048-atom test parents to 119.6. For each parent it retains the first saved frame whose largest component has soft core mass in [12, 35), and separately the first frame in [60, 100). A parent can contribute to both bands. The per-shard manifest lists every parent missing each band. The selection uses only mass at each saved instant. A full new 12.8-time-unit shooting window is generated even if the selected native frame was near the end of the parent trajectory. [Frozen fate protocol](../../configs/simulation/lj3d_spontaneous_fates_20261126.yaml)

The native collection is `lj3d-spontaneous-fates-20261126`. In each `test-NN/anchors/{small,medium}.npz`, `source_cell` maps rows back to original parents and `frame` stores the original macrostep. Arrays contain full-precision positions, velocities, trailing-smoothed positions, initial largest-component membership, all component labels, atom IDs, local order and soft masses. Recovery checks every parent coordinate frame, plus the final full-precision state and RNG, against the primary trajectory. Each eligible anchor has eight independent native continuations. The HDF5 files under `futures/test-NN/<band>/draw-NN/history.h5` contain 33 native frames with relative steps from 0 through 3,200. The stable IDs and per-atom component labels permit following the initial assemblage after a different component becomes the largest. The separately trained coordinate-potential descendants use the registry identifier `lj3d-coordinate-spontaneous-fates-20261126`.

All 32 parents reached the small band and 30 reached the medium band. Two parents, test-01/2 and test-01/5, did not enter the medium band within the observation window. This gives 256 small-anchor and 240 medium-anchor native continuations. Thirty parents contributed both bands. Full trajectory, atom identity and shared-restart verification passed for all 496 continuations. The primary launch positions were distinct from all 204 prior N=2048 launch fingerprints.

The native fate manifest SHA-256 is `2e53f25df111d2155e1cf070886699205ba56d2460b119659719aea60b9dff92`. The native archive passed byte comparison and SHA-256 verification on WORK (`0e86710b38dd165402f28c3f69576c4850eec96aae7809b034285f2d2aad0eb4`). The coordinate-trained archive has SHA-256 `21f45a118fbf0a9e12c367d0e300cc1d744a5e2c7712fdd5a6ea29662a8e8b72`. The total-force-trained forecasts from the same 62 exact anchors are registered separately as `lj3d-total-force-spontaneous-fates-20261126`.

The NVE training microhistories for that coordinate model are registered as `lj3d-coordinate-microhistories-20261126`. Each of 32 historical training parents supplies four fixed starting configurations at frames 0, 25, 100 and 250, for 128 records. Each record contains three float64 periodic position snapshots at a spacing of 0.004 LJ units. The fit uses position increments. Total-force supervision is tracked in the separate force-matched model family.

## Independent extension for spatial latent dynamics

The separate `lj3d-spatial-extension-20261126` collection adds 128 new training melts (16 batches) and 32 previously unseen test melts (four batches). Each new test melt has four native paths from an identical exact phase-space point with independent thermostat noise. The training pool now totals 224 parents, consisting of 32 originally assigned to training, 64 from the first spatial release and 128 from this extension. The first prospective test, all earlier test parents and the fate challenge remain outside training. The atomic size, potential, temperature, unpinned preparation, 0.4 native cadence and common 119.6 endpoint are the same as the first N=2048 release. The second prospective test uses separately assigned preparation and thermostat streams. [Frozen extension recipe](../../configs/simulation/lj3d_spatial_extension_20261126.yaml)

The extension manifest is `eb7550c32f92ff7d7ff2dbe4b773186bf4539289e23ac4dd197950541f748b39`. Its WORK archive passed byte comparison and SHA-256 rereading with digest `15a7faa93d80dd929517c884010ee89ef50928636daf862663c8aad61f7b87fd`. All 160 new phase-space launch coordinate hashes are distinct from the previous 96 spatial-release parents.

## Independent larger-box replication

One prespecified replication at N=4,000 adds 24 new test parent liquids and four native MD realizations per parent. Its six shards hold four parents each. Preparation seeds are 301126401 through 301126406. Extra thermostat seeds equal 301127400 plus ten times the zero-based shard and the native draw index (1, 2 or 3). The prior 16-parent larger-box sample retains its two-draw design. The forecast horizon, thermodynamic conditions and fitted radial potential coefficients are fixed across both larger-box samples. The replication uses separate native and learned-trajectory collections. [Frozen native replication plan](../../configs/simulation/lj3d_spatial_transfer_n4000_replication_20261126.yaml)

The registry keys are `lj3d-spatial-transfer-n4000-replication-20261126`, `lj3d-total-force-matched-n4000-replication-20261126` and `lj3d-coordinate-matched-n4000-replication-20261126`. The original and replicate cohorts retain their independent parent IDs, draw counts, fingerprints and analysis results.

The 24-parent native replication has 96 full trajectories. Verification checked shared launches, 300 native time points on every path, stable identities, independent continuations and distinct initial positions across all 40 larger-box parents. The new native manifest has SHA-256 `5b7c3c9917023a93a05ddba1702017dc506329ea2979b118408456f2171f0c51` and its verified WORK archive has SHA-256 `75a012e1db534a8ba96baa0826280f503cdee861186b9049e14c2154d960af2a`. The dataset registry records separate native and model archive fingerprints.
