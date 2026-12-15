# Local liquid experiments with FIB-WM v4.2

Run from the repository root. Start with a new output directory and use a separate directory for each curriculum. A short baseline run uses 16 observed fields (1.6 ps) and 16 forecast steps (1.6 ps).

```powershell
python -m tools.liquid.local_70_30 run --raw D:\md --out local_ni --arm v4_full96 --device cuda --forecast 16 --updates 100 --batch 1 --reader-updates 200 --draws 4
```

For a 960-step forecast (96 ps) with instantaneous velocities, use aligned `velocities_A_ps` in the input packets. The separate preparation command requires `--with-velocity`. The combined `run` command detects velocity arms automatically.

```powershell
python -m tools.liquid.local_70_30 prepare --raw D:\md --out local_v42 --forecast 960 --with-velocity
python -m tools.liquid.local_70_30 train --out local_v42 --arm v42_full --curriculum --updates 2600 --batch 8 --reader-updates 300
python -m tools.liquid.local_70_30 eval --out local_v42 --arm v42_full --draws 16 --labels auto
```

## Arms and curriculum

* `base96` uses the single-rate transition. The default `v4_full96` adds learned relaxation rates and trajectory scores. `v4_nocap96` uses the fixed persistence prior.
* `v42_vector`, `v42_variance`, `v42_tensor` and `v42_full` use the corresponding velocity moments in the observed prefix. `v42_shift` spatially shifts the entire velocity history as a control.
* All arms charge the operator KL with a default weight of 0.008. Use `--operator-beta` to change it. Every future step contributes to the state energy score.

With `--curriculum`, the total update budget is distributed across progressively longer horizons, ending at the requested forecast. The runner saves optimizer and random state in `resume.pt` after each stage and writes `done.json` after fitting the readers. Repeat the same command to resume.

Evaluation uses Steinhardt labels by default and includes PTM when `labels_ptm` exists. Use `label-ptm` to prepare those labels separately. The two readers share the same simulated fields. PTM results go under `ptm/`.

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

## Execution

CUDA uses fused AdamW, TF32, selective BF16 on supported GPUs and CUDA Graphs. Set `FIBWM_AMP=off` or `FIBWM_CUDA_GRAPHS=off` to disable those features individually. `FIBWM_COMPILE=auto` enables Inductor on Linux CUDA with Triton. Use `on` to attempt compilation elsewhere or `off` to disable it.

Training uses the available device memory to decide how many activations to retain. Evaluation groups parents by grid side and atom count. At 16 draws it batches four parents on grids through side 8 and two on larger grids. Rollout and decoding use 16-step blocks plus any shorter final block.
