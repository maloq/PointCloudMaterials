# Transferring an atomistic LJ interaction to two new quench temperatures

Two generic central radial force models were learned exclusively on the 32 original training parents of the 2,048-atom system at the reference quench protocol. One matched total Cartesian forces. The other fitted consecutive high-precision coordinate observations. Their spline coefficients, shared cutoff, periodic force integration, preparation, timestep, output cadence and crystal definition were fixed before this test. The new series changes only the Langevin thermostat target. The model that computes forces receives instantaneous geometry.

The 32 initial conditions are the full-precision starting phase states from the existing 0.55 replication. Four fresh independent native and four independently generated model branches per parent at each new temperature run to 119.6 LJ units. At that horizon paths without a confirmed event are right-censored. Comparing the three temperatures within the same parent controls for differences in initial liquid preparation. [Frozen model test protocol](../../configs/analysis/lj_atomistic_temperature_transfer_20261126.yaml) · [Score and event definitions](../../docs/metrics/lj_atomistic_temperature.md)

## Outcomes

Native MD confirmed 93, 90 and 54 births out of 128 paths at 0.50, 0.55 and 0.60 respectively. The total-force fit produced 104, 102 and 65; the position-only fit produced 99, 94 and 61. From 0.55 to 0.60 the model rates declined by 28.9 and 25.8 percentage points, compared with 28.1 in MD. All 12 original total-force checks and all 11 position-only checks passed at each new temperature. Both learned models had higher incidence than native MD at both new temperatures. The 0.55 to 0.50 effect on terminal incidence was small compared with parent sampling uncertainty. [Temperature curves, score table and interpretation](../../output/rate_memory_wm/lj-temperature-transfer-20261126/analyses/atomistic-transfer/README.md).

## Reproduction

Use the pointnet-torch214 environment. Each production call below owns the four preassigned thermostat streams for one shared eight-parent shard. A completed history is checked against its receipt before a rerun skips it.

```bash
for t in t050 t060; do
  for s in test-00 test-01 test-02 test-03; do
    for model in force-matched coordinate-matched; do
      python -m src.training_methods.rate_memory_wm.envs.learned_temperature \
        --arm "$model" --temperature "$t" --shard "$s"
    done
  done
done
```

The compact exporter takes a completed raw history, its shared launch NPZ and a new compact branch directory, in that order. It preserves the native time axis, all masses, bit-packed membership IDs, core-mass spatial grids, event-conditioned order/shape coordinates, the final restart and selected atomic snapshots. The same exporter serves the native and learned branches. Native full-precision phase snapshots at two intermediate times are captured separately by the native producer. The scientific scoring then uses the verified compact datasets and the native first-draw geometry for force diagnostics. Run the following in order after the datasets have been compacted:

```bash
for t in t050 t060; do
  python -m src.training_methods.rate_memory_wm.eval.temperature_atomistic audit --temperature "$t"
  for model in force-matched coordinate-matched; do
    python -m src.training_methods.rate_memory_wm.eval.temperature_atomistic report \
      --arm "$model" --temperature "$t"
  done
done
python -m src.training_methods.rate_memory_wm.eval.temperature_overview
```

The independent production seeds and launch receipts are available in the frozen protocol and the operational bundle. Seven initial workers completed the total-force arm; a CLI filename collision interrupted their handoff to the coordinate arm and prevented an eighth worker from starting. The recovery used a separate learned-model entry point and the original seeds. It verified completed files before continuing. [Launch and recovery records](../../output/rate_memory_wm/lj-temperature-transfer-20261126/technical/atomistic/initial-partial-failures.json)
