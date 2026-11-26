# Fixed-horizon unseeded LJ birth histories

Forty-eight independent 2,048-particle parent liquids have complete native trajectories to 119.6 LJ units. Four batches of eight parents supply training data. Two independently seeded batches of eight are reserved for testing. The historical four-parent cold trajectory and the separate shooting dataset have different preparation seeds. No parent in the new release shares its launch coordinates with another new parent.

The [frozen recipe](../../configs/simulation/lj3d_melt_birth_fixed_20261126.yaml) uses the original unseeded LJ simulator, the shifted Lennard–Jones potential with cutoff 2.5 σ, density 0.982, and the historical unpinned liquid preparation. The thermostat is held at reduced temperature 0.55 after preparation. The integrator advances in float32 with timestep 0.004. Every parent has exactly 300 saved frames at integer steps 0, 100, …, 29,900. The post-event window equals the integration cap, so any birth leaves the common end time intact.

The dataset registry key `lj3d-melt-birth-fixed-20261126` resolves to the collection on SCRATCH. Its `manifest.json` identifies the six `<shard>/history.h5` files with SHA-256 and per-parent initial-coordinate fingerprints. Each file uses the [existing LJ history format](lj_melt_20261126.md). Arrays `positions` and `smoothed_positions` have shape (300, 8, 2048, 3). The stored float16 coordinates retain exact atom order. Per-atom `component_id`, `largest_member`, `q4_bar`, `q6_bar`, `w_core` and `w_pre` come from the original float32 trailing-window coordinates. `n_core_pre` contains the two soft component masses. The saved full-precision final positions, velocities and CUDA RNG are retained in each batch. Role and batch seed are declared in the registry, native recipe and manifest.

The `complete.json` event is the earliest confirmed onset **within the batch**. For cell-specific birth statistics apply the existing six-frame mass, growth and atom-ID continuity rule to each cell independently. Source IDs combine the batch name and zero-based cell ID.

To regenerate into a fresh collection using the pointnet-torch214 environment:

```bash
python -m src.training_methods.rate_memory_wm.envs.melt_cohort freeze
python -m src.training_methods.rate_memory_wm.envs.unseeded --config "$collection/recipes/train-00.json"
python -m src.training_methods.rate_memory_wm.envs.melt_cohort restart --shard train-00
python -m src.training_methods.rate_memory_wm.envs.melt_cohort verify
```

Repeat the simulation and restart commands for the six declared shards before verifying. The restart command uses an NVIDIA L40S and reconstructs `<shard>/launch_state.npz`, including float32 starting positions, smoothed positions, velocities, fixed atom IDs, step zero and exact CUDA RNG. The replay checks all saved coordinate frames at storage precision and terminal positions, velocities and RNG bitwise. The frozen recipes, job logs, per-shard checksums and simulation outputs are staged as a single verified archive on WORK in `archives/lj-melt-20261126/`.

The manifest fingerprint is `a81d9668bca3a26276e378df8dcec1320a7ec080071e73320a61ceaac44fcd9c`. The complete archive fingerprint is `bfe3ead58a263ef60cef5e504bd8ec27fde49d166b5026c83322eee8a466e40a`. The archive passed a byte comparison against the simulation release and a SHA-256 re-read.

## Independent confirmation melts

The registry key `lj3d-melt-birth-confirm-20261126` contains 16 additional test parents at the same physical settings and complete 300-frame cadence. Shards `confirm-00` and `confirm-01` each hold eight parents, from seeds 261126301 and 261126302. The first-frame coordinate audit found zero matches against the 48 parents in the fixed release, four historical cold parents and 40 shooting launch geometries. The separate confirmation release includes the original histories, final simulation states, role assignments and checksum manifests. [Frozen confirmation recipe](../../configs/simulation/lj3d_melt_birth_confirm_20261126.yaml).

The manifest fingerprint is `6d9de111165825d13dec2ebf7a1c534015987c29a6f4f0f7b726e8e62d3483c4`. The archive `lj3d-melt-birth-confirm-20261126.tar.zst` passed a byte comparison with the release and a SHA-256 re-read, fingerprint `ea959b9dc537c7dce12b0cfd3dc366340543213fd8256a310735127a66a8ed16`.

## Atomistic surrogate descendants

The separate registry key `lj3d-tabulated-birth-20261126` identifies the atomistic surrogate rollouts. The radial force surrogate fits analytic LJ targets at distances observed in the 32 training launches of the shooting study. It uses 2,049 radial knots and 8,193 squared-distance table points for runtime interpolation. Its ensemble includes eight stochastic continuations per historical cold parent to 79.6 and one continuation per fresh held-out parent to 119.6. The new held-out descendants share their parent initial states with the reference MD under test-00 and test-01. They are dependent realizations for matched evaluation. The archive `lj3d-tabulated-birth-20261126.tar.zst` has SHA-256 `3068c0cf1d484ba72759597845b2028814516e7fdbfaad75e5739c1e84eff08a`.
