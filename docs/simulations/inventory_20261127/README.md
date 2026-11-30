# MD simulation datasets on gpu-gw, November 27, 2026

The project has atomistic histories for **Al, Ni, Ti, Mg, Ta, and monatomic Lennard-Jones (LJ)**. The [full path list](paths.md) identifies individual campaigns, published sources, archive files, coordinate and velocity evidence, and older registry entries. Source counts below refer to the named cohort. The same melt can occur in a main history, several shooting experiments, an event catalogue, and a storage conversion.

## Aluminium

| Collection | Retained observations | Where to look on the cluster |
|---|---|---|
| Main dense Al crystallization, `al-main-010ps-20260927` | 150 native histories of 70,304 atoms, positions and velocities every 0.10 ps. The saved timelines give 502,260 frames and 126–600 ps per trajectory. | `/store/PERSO/vmorozov/simulations/al-main-010ps-20260927-source*`. The 150 are canonical sources 0860–1009. Failed or stopped attempts have separate entries. |
| Uniform-temperature birth screen, `al-birth-uniform-20260926` | 22 fresh sources at 400–500 K, 70,304 atoms, positions and velocities every **0.15 ps**, 31,932 frames. Actual spans are 99–493.5 ps. | `/store/PERSO/vmorozov/simulations/al-birth-uniform-20260926-source*` |
| V100 dense and birth-focused shooting | 7 completed original branches, 25,867 frames, and 33 completed birth-focused branches, 66,333 frames. All have native 0.10-ps positions and velocities and inherit their parent ancestry. | STORE `simulations/al-dense-shooting-v100-20261007-source*` and `simulations/al-birth-focused-v100-20261007-source*` |
| Six native 0.30-ps position-shooting campaigns | 680 catalogue views from 20 recorded ancestors. The six campaigns comprise the 15-ps four-shot top-up and the 48-ps one-shot, two-shot follow-up, 40-branch, four-shot top-up and eight-shot sets. Some top-up trajectories are partial. | Four archives under `/store/PERSO/vmorozov/archives/20261023/`. The two-shot follow-up and eight-shot sets have loose WORK trees and staged WORK archives. All six have SCRATCH recovery directories at the time of inspection. [Repacking record](../../storage/repacking_20261023/README.md) |
| Nested shooting pilot and its fixed-24-ps version | Two retained 70,304-atom collections. The pilot has mixed saved spacings. The compatible export has 24-ps tracks with 81 saved frames. They share ancestry. | WORK `simulations/al_meam_nested_shooting_pilot_70304_400-500K_20260902*` |
| Precision and memory runs at 500 K | Three Q/V histories of 70,304 atoms, each 192 ps at 0.075 ps, 2,561 frames each. | STORE `simulations/memory-al-precision-20260917-source00{0,1,2}-T500` |
| 100,000-atom Al crystallization at 450 K | The incomplete source retains a 7,486-frame coordinate array. Its historical record ends near 748 ps. | WORK `simulations/al_meam_crystallization_100k_450K_20260911` |
| Million-atom Al at 450 K | Original 300-ps melt and 400-ps production coordinate histories in a verified archive. A separate velocity replay stopped at segment 26 after failing its agreement check. Its partial Q/V belongs to that continuation. | STORE `archives/20261023/al_meam_1m_450K_400ps_with_melt_20260913T205405Z.tar.zst`. Replay archive on WORK under `storage-repack-20261023/archives/`. [Replay protocol](../al_million_velocity_replay_20261007.md) |
| Six large-cell Al EAM branches | 1,048,576 atoms, six 24-ps trajectories, 241 position frames each at 0.10 ps. | `/work/PERSO/vmorozov/datasets/zr_al_mg_initial_6x24ps/branches/Al` |
| Matched CPU/GPU and seeded-growth controls | The 16,384-atom, 450 K comparison includes 200-ps histories. The Blackwell MEAM study retains separate control/validation trajectories. | STORE `simulations/meam-md-al16k-450K-200ps-20261004` and `simulations/meam-gpu-blackwell-20261004` |
| Restart-based nucleus experiments | Recovery, rate calibration, extra negatives, nucleus controls, and dynamics ablation each retain trajectory arrays. Several futures use the same restart state. | STORE `simulations/nucleus_recovery-saved-state-20261004`, `nucleus-rate-calibration-20261005`, `nucleus-negative-extra-20261005`, `nucleus-controls-20261005`, and `nucleus-dynamics-ablation-20261006` |
| Short simulator-response collections | Al256 response atlas, local80 response and finite displacements, force-engine comparisons, geometry, initial-velocity, periodic and native-500-fs response, and continuous-motion continuations. The outputs include short simulated futures, response packets and numerical checks. The directory-level evidence varies by run. | Individual `response-*`, `local80-*` and `continuous-motion-*` entries in the [path list](paths.md) |
| Preserved 0.10-ps views from former 0.01-ps runs | Four Q/V views, 12,276 frames, from sources 0886 and 1004 and their prefixes. Prefixes overlap the corresponding source history. Native multi-frame 0.01-ps data was retired. | `/work/PERSO/vmorozov/simulations/al001-preserved010-20261023`. [Removal and preservation record](../../storage/al001_removal_20261023/README.md) |

The live **Al birth catalogue** indexes 207 exact 0.10-ps views, 153 recorded ancestry groups, 639,244 frames and 418 established liquid-origin PTM births. Its native 0.30-ps release indexes 680 views, 20 ancestry groups, 91,880 frames and 150 such births. Both manifests carry fingerprint `6ff8df6aa1c87240f177e5b5c4416ce7b62dd31f6d367cabb1bc94de4437b1e3`. These are labelled views of existing MD. The October 8 backlog of 78 views is reflected in the increase from 129 to 207. Label coverage outside the published populations, including the million-atom replay, requires separate evidence. The catalogue is under `/store/PERSO/vmorozov/experiments/nuclei_birth/al`. [Catalogue definitions](../../datasets/nuclei_birth.md)

The original 150 native **0.75-ps** Al production histories were deleted. The original melt restarts, prepared liquids and ancestry remain. The 150 new native 0.10-ps histories above use those ancestry records. Historical July/August MACE, EAM and MEAM directories and the independent-source recovery records appear individually in the path list. Their retained configurations, checkpoints, plots and endpoint arrays alone do not establish availability of the former time series. [0.75-ps retirement](../../storage/al075_removal_20261007/README.md) · [Snapshot cleanup](../../storage/store_cleanup_20261007/payload-cleanup-receipt.json)

## Nickel

All four native production cohorts use 32,000-atom Ni cells with the Mendelev 2012 EAM/FS potential. I checked each of the **90** position arrays and its saved timestep array and found matching frame counts at a uniform **0.10 ps**. All have velocity files. Together they hold **271,900 frames**. The readable campaign paths are under `/work/PERSO/vmorozov/simulations/`.

| Directory | Independent melts | Temperatures | Stored frames | Saved span per source |
|---|---:|---|---:|---|
| `ni-births-010-20261007` | 12 | 1100, 1200, 1300, 1400 K | 56,022 | 118–520 ps |
| `ni-births-010-20261007-extension01` | 12 | Same four temperatures, additional melts | 54,362 | 115–520 ps |
| `ni-births-lowT-010-20261008` | 36 | 950, 1000, 1050, 1100, 1125, 1150 K | 87,736 | 117–520 ps |
| `ni-births-lowT-010-20261012` | 30 | Same six temperatures, additional melts | 73,780 | 97–420 ps |

Separate Ni continuations cover **latent lifting**, **dense response paths** (300 original anchors, local positions, velocities and tangents every 5 fs through 100 fs), **density-rate response**, **phase NVE** (630 full-cell continuations, with a fixed 80-atom observation), and **ordering branches** (24 origin states, 16 perturbed velocities plus a control per origin in the recipe). For the last collection I found partial output and did not verify completion of every branch. Relaxed birth windows, quench repeatability and relaxation tolerance/speed comparisons are derived structures and minimization diagnostics. The relocation receipts identify thirteen WORK trees with corresponding SCRATCH recovery archives. [Ni relocation](../../storage/ni_relocation_20261024/README.md) · [Phase NVE protocol](../ni_phase_nve_20261013.md)

## Titanium, magnesium, tantalum and zirconium

| Material | Retained trajectories | Cluster location |
|---|---|---|
| Ti | 100,000-atom Kavousi MEAM source at 1250 K, 724 ps, plus six 240-ps position-conditioned branches from the same source. All seven position histories were present. Saved spacing 0.10 ps. The second-round directory holds launch records and logs. The earlier duplicate branch copies were removed. | `/work/PERSO/vmorozov/simulations/ti_ta_crystallization_20260907/Ti` |
| Mg | Six 24-ps EAM trajectories at 600 K, 1,048,576 atoms, 241 position frames per branch at 0.10 ps. | `/work/PERSO/vmorozov/datasets/zr_al_mg_initial_6x24ps/branches/Mg` |
| Ta | One 1,024,000-atom, 24-ps NPT baseline at 1900 K, 241 position frames at 0.10 ps. The independent original Ta snapshot collection also remains. Five later large-cell runs and 24 shooting futures were retired. | `/work/PERSO/vmorozov/simulations/ta_initial_model_1m_24ps_npt_20260905`. [Ta retirement](../../storage/ta_simulation_removal_20261003/receipt.json) |
| Zr and Al–Ni | Static structures are present. The rejected reconstructed-potential Zr MD branches were removed. No retained production time series for Zr or Al–Ni was verified in the project holdings. | `/work/PERSO/vmorozov/datasets/Zr` and `/work/PERSO/vmorozov/datasets/Al50Ni50`. [Zr removal](../ti_ta_crystallization/technical/zr_removal.json) |

## Lennard-Jones

The multitemperature spontaneous-birth swarm contains **2,048 atoms, 1,200 anchors, and 32 futures per anchor**. Its stored metadata records **600 parent melts** and 198 parents with spontaneous births. It includes six parent temperatures in reduced units, from 0.48 to 0.84. The WORK dataset name resolves to the same SCRATCH Zarr store at `/scratch/PERSO/vmorozov/PointCloudMaterials/datasets/lj3d_spontaneous_birth_multitemp_n2048_1200x32.zarr`. I checked the future-field array header and a chunk. The two older registered 800 × 32 seeded and spontaneous Zarr stores were absent at their cluster dataset paths.

The November 26 campaign has 28 directories in `/scratch/PERSO/vmorozov/PointCloudMaterials/simulations/`. The [full path list](paths.md#november-lennard-jones-collections) gives every directory and the sampled data file.

| Family | Holdings |
|---|---|
| Native unseeded melt and birth | Standard and cold unseeded histories, fixed-duration birth histories, a confirmation set, a 40-anchor × 32 shooting swarm, and spontaneous-fate continuations. The two unseeded completion records report 1,001 and 200 written frames respectively. |
| Native spatial dynamics | 96-parent and 160-parent collections at 2,048 atoms, with four-thousand-atom transfer and replication cohorts of 16 and 24 parents. The main spatial manifests record 300 frames, spaced by 0.4 reduced time units. |
| Native temperature transfers | Melt simulations at reduced temperatures 0.50 and 0.60. Each manifest records 32 distinct parents and 128 paths. |
| Model comparisons and derived data | Matched coordinate-model and total-force-model rollouts, including 4,000-atom replications, temperature and fate comparisons, plus tabulated-force trajectories and native coordinate microhistories. These share starting states or training data with physical cohorts. |
| Packaged and derived products | Three WORK archive groups cover melt, spatial and temperature studies. SCRATCH also holds the `local_latent_sim_data` gridded train/test HDF5 files, a latent train/test export in `lj-transition-20261126`, and `lj-prestructure-layer-inputs.h5`. |

## Local MD windows and relaxed views

IDS `/home/ids/vmorozov/training-cache/` also holds smaller observations cut from these histories. The Al `continuous-motion`, `birth-prediction`, `nucleus-histories`, and `response-birth` families retain selected observation windows, labels or local positions and velocities. The Ni `ni-latent-sim`, `ni-latent-flow`, `ni-phase-history`, and `ni-ordering-flow` families include selected local sequences and their measurements. Their independent-source counts come from the parent MD. Al relaxed-cell and relaxed-neighborhood views and Ni quench products preserve a different observable from a finite-temperature trajectory. [Al pool](../../al_research_pool.md) · [Dataset index](../../../DATASETS.md)

## Verification and limits

The cluster and current checkout have the same 513 registry IDs. The [path list](paths.md) covers all 350 entries marked as simulations, additional simulation-root records, the two Al event views, the registered LJ entries and the November collections discovered on the cluster. I used named paths and existing manifests for STORE, checked archive existence against relocation receipts, and read coordinate headers, timeline arrays or representative HDF5 datasets on the available paths. An archive-existence check uses its earlier verification receipt. It does not rehash the archive today.

The Slurm snapshot showed one interactive shell allocation and no separately named MD job running or queued. Processes inside that allocation were not visible from the gateway. A historical producer state of “running” is insufficient to determine current execution. This inventory covers PointCloudMaterials holdings on this cluster. The separately documented H200-server copies have no verified cluster location here.
