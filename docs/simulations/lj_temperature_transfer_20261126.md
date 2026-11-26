# Temperature transfer from the same unseeded LJ melts

Two production temperatures, 0.50 and 0.60 in reduced Lennard–Jones units, use exactly the 32 held-out phase points of the 0.55 spatial extension at density 0.982. The four test shards retain eight independent 2,048-atom cells each. A parent is the source shard and zero-based cell index. Each parent has four new independent Langevin draws per new temperature. The reference 0.55 draws come from the existing release. There are 32 distinct initial configurations in the three-temperature comparison. [Frozen native recipe](../../configs/simulation/lj3d_temperature_transfer_20261126.yaml)

The source preparation used a fully mobile liquid with zero selected seed radius. The original disordered, unpinned cells were melted with the thermostat set to 5.0, quenched during preparation to 0.78 and advanced another five 0.4-unit segments at 0.78. The shared launch file provides float32 positions, velocities and trailing-smoothed coordinates. Changing the production thermostat leaves the initial velocities intact. There is no production velocity rescaling or temperature-dependent parent selection. All runs use the source box, a 2.5 cutoff, a Langevin damping rate of 0.5 and a 0.004 integration step. Production outputs contain 300 time points at spacing 0.4, from 0 to 119.6, including trajectories without a confirmed birth.

## Physical outputs

The native simulator records a COM-corrected per-cell kinetic temperature at every observation as the sum of squared peculiar velocity components divided by (3(N-1)), with unit atom mass. The compact record retains that series, soft core and precursor mass, stable atom IDs, packed largest-component memberships, adjacent atom-ID overlap, first onset and confirmation, and the 8³ largest-component soft-core map. A separate onset file stores the per-atom structure and membership for the first qualifying event. A value of −1 for the onset frame identifies a censored path. Each native draw retains its final float32 position and velocity arrays and RNG state. Native draw zero also retains float32 phase points and trailing-smoothed positions at 40 and 80 units in `context_state.npz`. Other selected snapshots preserve the original float16 observation precision. Compact subdirectories use `compact/test-NN/draw-NN`. Raw files on SCRATCH use `test-NN/draw-NN`.

The dataset registry contains `lj3d-melt-temperature-t050-20261126` and `lj3d-melt-temperature-t060-20261126` for native MD. The independent frozen radial interaction descendants use `lj3d-force-temperature-<arm>-20261126` and `lj3d-coordinate-temperature-<arm>-20261126`, where `<arm>` is `t050` or `t060`. All forecasts use separate thermostat noise streams. The transfer changes the noise amplitude in the physical integrator and uses the original trained interaction coefficients. [Frozen interaction forecast recipe](../../configs/analysis/lj_atomistic_temperature_transfer_20261126.yaml)

Native and learned collections each have their own compact archive. The native WORK directory is `archives/lj-temperature-20261126/`. Learned-model archives are kept in `archives/lj-melt-20261126/`. The global manifest contains the parent IDs, core histories' derived results, artifact fingerprints and the exact interval of observation. Every compact branch records the fingerprint of the corresponding uncompressed source HDF5.

## Native temperature audit

The same 32 phase points had mean instantaneous COM-corrected kinetic temperature 0.86064 at launch. The thermostat setting during their prior preparation was 0.78. The table uses all four native paths from each parent. An event requires the full six-frame persistence criterion by 119.6.

| Production thermostat | Confirmed paths | Mean kinetic temperature at 40 | At 80 | At 119.6 |
| --- | ---: | ---: | ---: | ---: |
| 0.50 | 93/128 | 0.49954 | 0.50133 | 0.50109 |
| 0.55 | 90/128 | unavailable | unavailable | 0.55090 |
| 0.60 | 54/128 | 0.59788 | 0.60111 | 0.59988 |

All 12 paths within each parent share its exact starting phase point, and their first propagated coordinates differ. The raw 0.55 reference provides full-precision velocities at launch and at the terminal state. Each new native archive passed a complete byte comparison against its compact release and a second checksum read on WORK.

- `lj3d-melt-temperature-t050-20261126.tar.zst` has SHA-256 `99e5fc6905e2ee0163fb39c3fcbaf429afa479d6ffda3e907c88fbdc5bcdb3dd`.
- `lj3d-melt-temperature-t060-20261126.tar.zst` has SHA-256 `f3ac301485df950cb0a498de53dadea9ffbb79babca3b923f15a934fcaf85d29`.

[Parent-level temperature audit and intervals](../../output/rate_memory_wm/lj-temperature-transfer-20261126/technical/native/paired-native-audit.json)

## Reproduction

In the `pointnet-torch214` environment, freeze into a fresh collection. Generate all four registered shards and all four native draws for each temperature before publishing the release.

```bash
python -m src.training_methods.rate_memory_wm.envs.temperature_transfer freeze
python -m src.training_methods.rate_memory_wm.envs.temperature_transfer run --arm t050 --shard test-00 --draw 0
python -m src.training_methods.rate_memory_wm.envs.temperature_release t050
```
