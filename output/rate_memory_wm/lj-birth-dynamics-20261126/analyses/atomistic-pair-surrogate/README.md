# Spontaneous nucleation with learned pair forces

| Fixed test cohort | Native MD | Force table | Observation |
| --- | --- | --- | --- |
| 16 independent fresh melts, one trajectory per method and parent | 14/16 | 13/16 | Through 119.6 LJ time units |
| Same four historical melts, with eight surrogate thermostat draws per parent | 2/4 | 7/32 | Through 79.6 LJ time units |
| Historical melt 0, included in the previous row | 1/1 | 4/8 | Native onset at 72.8 LJ time units |

Eleven of the fresh parent pairs produced a birth under both methods, two under the surrogate alone and three under native MD alone. The median onset among observed births was 79.4 LJ time units for native MD and 85.2 for the surrogate. The independent-parent Wilson 95% intervals for the birth fraction are 0.640–0.965 and 0.570–0.934. One thermostat draw per method and fresh parent supplies limited information about the conditional birth probabilities for individual melts. The four historical parents were selected for illustration and use a shorter observation horizon.

## Model and protocol

The representation keeps all positions and velocities, Newtonian pair symmetry and the source Langevin integrator. Train pair distances come from the last observed snapshot of each of the 32 training launches in the historical shooting release, across eight training parents. Supervision is the analytic LJ pair force coefficient at the sampled distances. A PCHIP spline through 2,047 distinct empirical knots supplies the 8,193-node inference table. The simulation interpolates coefficients from this table, with the source periodic cutoff, distance floor and total-force clipping. Its training-geometry component RMSE is 0.000113 against a reference force RMS of 15.259. This is a force-supervised atomistic positive control. The separate latent predictor has substantially less access to state and training targets.

The model and cohort size, propagation horizon and thermostat seed rule were fixed in the YAML before surrogate rollouts. The fresh surrogate and native runs share full-precision initial particle positions, velocities and smoothed positions. Native reruns from these restarts matched the entire saved trajectories and terminal states bitwise. The historical restart replays the original liquid preparation and checks initial instantaneous and smoothed positions against the archived float16 coordinates. Production uses independent new thermostat draws. Temperature sets the integrator bath and the model only reads particle geometry and pair distances to compute forces. No true future state enters the surrogate integrator.

Birth requires six consecutive stored frames above 200 in the core mass of the largest cluster, an increase from the first to the last frame, and at least 50% adjacent membership overlap measured against the smaller cluster using persistent particle IDs. The terminal five saved frames cannot be assigned onset without future confirmation. Evaluation recomputes events from full pre-quantization masks and masses. Coordinates are saved at intervals of 0.4 LJ time units. All paths are followed through their full horizon. The left plot shows the time of confirmation; onset is 2.0 LJ time units earlier.

## Reproduction

Run in the repository root using the pointnet-torch214 environment. The config is `configs/training/lj3d_radial_force_20261126.yaml`. The training run and its aggregate test results are in [Weights & Biases](https://wandb.ai/teshbek/PointCloudMaterials/runs/lj-tabulated-forces-20261126).

```bash
python -m src.training_methods.rate_memory_wm.lj_pair_surrogate fit
python -m src.training_methods.rate_memory_wm.lj_pair_surrogate historic-restart
for shard in historical-00 historical-01 historical-02 historical-03 test-00 test-01; do
  python -m src.training_methods.rate_memory_wm.lj_pair_surrogate rollout --shard "$shard"
done
python -m src.training_methods.rate_memory_wm.eval.lj_pair_birth
```

The technical directory contains the fitted table, training receipt and trajectory-level event timing with censoring. The simulation archive includes all instantaneous and smoothed coordinates, per-atom order and membership, starts, final restart states, the frozen force table and source fingerprints. The six shards refer to native parents in `lj3d-unseeded-cold-20261126` and `lj3d-melt-birth-fixed-20261126`. The prior short training audit is in the parent run's technical directory.

The paired atom snapshots in `plots/paired-atoms.png` use the same central slab of the periodic box at 0, 40, 60 and 79.6 LJ time units. The lower row is the lowest numbered surrogate draw with confirmed birth in historical melt 0. Run `PYTHONPATH=. python output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/atomistic-pair-surrogate/technical/plot-paired-atoms.py` to render the figure and its numerical receipt.
