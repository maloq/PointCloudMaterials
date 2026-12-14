# Local liquid experiments and acceleration audit

From the repository root, use a new output directory for each prepared dataset.

```powershell
python -m tools.liquid.local_70_30 run --raw D:\md --out local_ni --arm v3_full96 --device cuda --forecast 16 --updates 100 --batch 1 --reader-updates 200 --draws 4
```

For separate stages, use the same output directory and arm.

```powershell
python -m tools.liquid.local_70_30 prepare --raw D:\md --out local_ni --forecast 16
python -m tools.liquid.local_70_30 train --out local_ni --arm v3_full96 --updates 100
python -m tools.liquid.local_70_30 eval --out local_ni --arm v3_full96 --draws 4
```

The CLI defaults to CUDA when PyTorch exposes it. Use `--device cpu` to exercise the tensor implementation on CPU. The standalone training budget is independent of the cluster curriculum. A small update count checks execution only.

## General dynamics and curriculum

For a 96 ps forecast from 16 observed fields (1.6 ps), run

```powershell
python -m tools.liquid.local_70_30 run --raw D:\md --out local_v4 --arm v4_full96 --curriculum --forecast 960 --updates 200 --batch 1 --reader-updates 200 --draws 4
```

The default arm remains `v3_full96`. The three v4 arms use the all-step state score with extra weight at short horizons, multi-lag increments, field and increment correlations, and fixed-site trajectory patches. The default operator price is 0.002 for v4 and zero for v3. Set `--operator-beta` to override it.

* `v4_traj96` adds trajectory scoring, cage context and coherence to the combined v2 model.
* `v4_channel96` uses general history descriptors, two shells, learned relaxation times and a separate 64-bit budget at each site. Scalar–field products and differences of learned site potentials act on every block.
* `v4_full96` redistributes the same total budget over space. Each step and draw must average at most 64 bits per site. The reported maximum is over those spatial averages.

For 80, 240, 480 and 960 steps, `--curriculum` uses the cluster schedule. That schedule includes 1,200 local and 240 mixed updates, followed by four rounds of 32 short updates and `--updates` origin updates. The local `--batch` caps each scheduled batch. Other horizons above one step use a short warm-up and a full stage, with at least one update each. Without the flag, `--updates` is the total training budget. Local stages always start at the observed hold prefix. Within each grid size, the sampler cycles through material, temperature and tertiles of mean squared compact q6 changes in the first 16 fields. All future fields remain targets.

The runner saves optimizer and random state in `resume.pt` after each curriculum stage and publishes `done.json` after fitting the readers. Repeat the command to resume. To compare arms, reuse the prepared split with `train` and `eval`. Each arm has its own weights. The latest curriculum uses the shared checkpoint files, and each evaluation replaces the previous tables.

## Passive audit

Every evaluation writes `eval/audit_table.csv` and `eval/audit_summary.json`. Values are parent averages. Each row gives the number of contributing parents and the horizon or lag in steps and ps. Missing estimates have zero contributors and a null value.

* Event rates use confirmation times, four steps after the onset times in the original CSVs. The short and full horizons are 240 and 960 steps (24 and 96 ps), or a quarter of the available forecast rounded down to at least one step and the full forecast for shorter runs.
* Temporal diagnostics use all 13 compact q6 components. Standard deviations pool consecutive forecast increments within each draw. C6 removes the spatial mean in each frame and pools products every 32 origins. The observed endpoint supplies the additional frame when the lag equals the forecast.
* Spatial ranks compare Q6 magnitudes at step 16 (1.6 ps) or the last available step. The first graph core30 peak in each draw contributes to a site histogram. Its top-decile score and the initial Q6 baseline split ties fractionally at the true persistent-mass peak, conditional on MD confirmation.
* Same-temperature Brier comparisons require at least two held-out parents at the same material and temperature. They use the audit's smoothed leave-one-out rate and exact expected permutation loss minus model loss.
* Active and quiet sites are the top 10% and bottom 50% by simulated compact q6 increment norm at each step and draw. Entropy is computed from actual site KL shares and divided by the log of the site count.

## Data and isolation

* Place one complete trajectory per NPZ under the raw directory. The reader skips `diagnostics.npz`. Provide a numeric parent seed, material, target temperature and MD timestep in ps. The reader accepts JSON and scalar NumPy dictionary metadata. It validates every saved interval at 0.1 ps. Legacy `dt_ps` is the integration step unless a saved interval of 0.1 ps is accompanied by a stride.
* The hold index is relative to the supplied array. Without it, the reader uses the cooling duration and the first raw timestamp. The default window needs 33 raw frames starting at the hold. There are 16 observed fields (1.6 ps) and 16 forecast steps (1.6 ps). For 96 ps use `--forecast 960` with 977 raw frames. The operator advances by 0.1 ps in training and free simulation. Every future step contributes to the energy loss.
* Parent IDs and declared initial hashes must be unique across the full dataset. The additional SHA-256 covers the initial positions relative to the box origin and the box lengths as little-endian float32. This conservatively rejects identical initial coordinates even if velocities differ. It cannot detect arbitrary translations, atom permutations or different excerpts of the same melt with different IDs. Supply stable parent IDs.
* The lowest sorted seeds in each material and temperature group enter training. Integer allocations follow the nearest feasible 70% total, distributing remaining slots by the largest shortfall and breaking ties by material and temperature. Each group needs at least two parents and contributes to both sets. Check `manifest.json` for the realized ratio.
* Only training fields calibrate and train the world model. The two passive readers fit training labels separately using eight sampled five-frame windows per parent. The graph reader estimates local connectivity and the structural reader estimates all seven aggregate counts. Neither feeds back into the dynamics. Test evaluation uses the observed prefix and public geometry only. The saved labels supply the scoring reference.

Training writes `<arm>.pt` and `metrics.jsonl`. Evaluation writes `parents.csv`, `points.csv` by temperature and `scores.csv` by material, size, reader and event. Re-evaluating in the same folder replaces the CSVs. Onsets use the first of five consecutive future hits. The core proxy already incorporates five-frame survival. Censored times use the last possible start. With fewer than five future steps, only framewise errors are informative. The graph core proxy measures surviving mass within a current connected region, whereas the reference requires joint component membership across all five frames.

## Physics and hot paths

| Area | Work performed | Remaining constraint |
| --- | --- | --- |
| Projection | Tiled four-neighbor median, ragged periodic cell lists, Cartesian real harmonics, shared bonds, bounded voxel stencils and separate row and column normalizations | FP64 and indexed additions protect numerical accuracy. Highly crowded cells increase candidate storage. |
| Labels | Per-frame volume sets the neighbor scale. Normalized q6 and q4 similarities select coherent bonds. Minimum-root graph contraction and integer tuple compression preserve five-frame membership across batches. | These are Steinhardt proxies. Validate thresholds against independent atom-level labels on the training parents before interpreting phase fractions. |
| Meter | Device-cached periodic neighbor tables, shared descriptor computation, batched graph contraction and deterministic peak-site ties | Legacy totals round after each FP32 addition, so this reduction runs in site order over the batch. Graph convergence checks synchronize periodically. |
| Dynamics | Both radial shells share a forward FFT. The density filter is computed once per geometry. Local training stages pinned host batches on CUDA and uses block recomputation for long or large windows. | Time steps remain sequential. Full BPTT retains latent states and all decoded steps. Host RAM must accommodate training panels. GPU memory still scales with grid volume, batch and forecast. |

For a scalar pitch `p = L/(side*r0)`, the decoder normalizes both scales to `sum(rho) = N/p³`. Public atom counts take precedence. At fixed occupancy, scaling 2,048 by `(side/8)³` gives 6,912 at side 12 and 8,788 at side 13. Both grids can represent 8,192 atoms. A volume ratio using `side*p` would also assume constant reduced density and a known reference pitch during NPT. The side-only estimate is reserved for missing counts. The legacy eight-cube default stays at 2,048. Orthorhombic projection uses a compact radius of one voxel per axis, physical Gaussian distances and the actual voxel volume. The existing isotropic world model uses a volume-equivalent pitch, so an elongated box is an approximation for its radial convolutions.

## Local measurements

Medians in milliseconds after one warm-up and five timed calls with a single CPU thread and PyTorch 2.15.0+cpu. The machine exposed an NVIDIA GPU to the driver, but this PyTorch build could only run CPU kernels.

| Operation | Baseline | Tensor path |
| --- | ---: | ---: |
| Ni 2,048 atoms, side 8, one field | 41.36 | 141.86 |
| 64 random graphs, side 8 | 3.94 | 18.04 |
| 64 random graphs, side 12 | 12.59 | 56.70 |
| Two shell convolutions, shape (2, 16, 512, 88) | 89.40 | 68.83 |

The projection used frames 215 and 216 of `ni2048-T1000-melt00.npz`, with the previous frame expressed in the current box. The maximum absolute field error and the number of differing float16 values were zero. Component results matched Numba exactly on both batches. The shell outputs matched bitwise. SciPy and Numba remain faster CPU choices for these projection and graph inputs.

On CUDA, first repeat the parity suite and time synchronized calls, including peak allocated memory at 16,384 atoms. Profile scatter contention, graph compaction, FFT workspaces and activation recomputation before changing precision or fusing kernels. TF32 and mixed precision were left unchanged to preserve the rate bound and equivariance checks.
