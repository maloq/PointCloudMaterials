# Does the Ni latent simulator preserve pre-ordered liquid conditionally?

## Question

In present-liquid test windows, actual MD spends 20.90% of the next 6 ps in the
operational high-order-liquid bin and the October 18 direct joint flow predicts
20.25% (source-balanced means; [progress report](../ni_latent_validation_20261018/RESULTS_FULL_TEST_PROGRESS.md)).
A matching mean does not show that the generator knows *which* windows become or
stay ordered: the per-window occupancy MSE was 0.0419 (about 20 points RMS). The
question is whether the frozen generators reproduce pre-ordering **conditionally on
the observed history**, per window and lag, or only its **marginal** frequency, and
whether any conditional content adds nucleus-birth information.

Ordered liquid ("pre-ordered") means qbar6 and l6 coherence both above a train-liquid
quantile and not crystalline (`ni_kinetic_latent/assessment.py`). It is an
operational bin, not an established phase or a proven nucleation precursor.

## Hypotheses and decision rules

Frozen before any generated path is scored. Skill = 1 - MSE_model/MSE_baseline of
per-window future ordered occupancy, 95% whole-ancestor bootstrap intervals (1000
draws, shared across methods). Primary definition: probe crystalline mask, q = 0.8.
Each horizon (1, 3, 6 ps) and treatment gets its own verdict; no multiplicity
correction, so the 6-ps row is the headline and the others are supporting.

- **H0, marginal only.** The generator matches occupancy but its per-window
  predictions are no better than training climatology or than the same generator
  fed another ancestor's history. Verdict `marginal_only`: the lower skill bound
  vs climatology **or** vs shuffled history is <= 0.
- **H1, conditional.** Lower skill bound > 0 vs **both** climatology and shuffled
  history, **and** the origin-ordered memory gap (mean over tau = 0.1..6 ps of
  generated minus MD P(ordered at tau | ordered at origin)) has its whole 95%
  interval inside +/-0.05. Verdict `conditional`.
- **H1', conditional with distorted memory.** Skills pass but the memory gap
  interval is outside the margin with |gap| > 0.05 (`conditional_memory_distorted`)
  or straddles it (`conditional_memory_inconclusive`). Conditional information is
  present but its persistence time is wrong.
- **Beyond simple history** (reported, not a verdict): lower skill bound > 0 vs
  the train-fitted ridge on the four observed frames. Failing this means the
  generator's conditional content is no more than a linear readout of the past.
- **Robustness.** A verdict is considered robust only if q = 0.7 and q = 0.9 give
  the same verdict (threshold sensitivity, same rule).
- **Nucleation link (H2).** Generated ordering summaries add birth information if
  history+generated beats history alone **and** history+shuffled-generated, with
  the NLL (primary) and Brier difference intervals below 0. AP/AUROC differences
  are reported as diagnostics only and decide nothing.

Interpretation of the outcomes: `conditional` + H2 positive -> the simulator
carries usable pre-ordering information; `conditional` + H2 null -> conditional
but redundant with observed history for births; `marginal_only` -> the 20% match
is a frequency match, and ordering identity must come from elsewhere (longer
history, regional context, or a spatial model).

## Treatments (frozen final checkpoints, no retraining)

| Study | Treatments | Seeds |
|---|---|---|
| October 18 validation (`validation_20261018.json`) | `raw_direct_block` (direct244 joint flow), `bounded_direct_block`, `vae_block_long` (VAE32 joint flow), `vae_mdn_long` (VAE32 autoregressive MDN) | 3 each |
| October 19 ordering (`ordering_20261019.json`) | `local4`, `local13`, `regional4`, `regional13`, `bottleneck128`, `dense_value`, `dense_derivative` | 3 each |

Birth readouts (expensive): `oct18/raw_direct_block`, `oct19/local4`,
`oct19/local13`, `oct19/regional13`. Seeds are pooled into one equal-weight
ensemble per treatment; per-seed rows are exported too. No checkpoint is selected.

## Data and split

The sealed 21,600-window native bank shared by both studies: train 6,720 windows /
28 ancestors, test 14,880 / 62 ancestors (all non-train original roles mapped to
test, originals kept as provenance). Panel: test windows whose origin is PTM
noncrystalline with crystalline fraction <= 0.05 (8,147 eligible), hash-ranked up
to 24 per ancestor/regime, independent of every future value: **2,522 windows,
62 ancestors**. Thresholds, standardization and all baselines use present-liquid
**train** windows only (3,474). The q = 0.8 threshold is recomputed and checked
against the frozen October 18 diagnostic; the run fails if they differ.

Inputs: only the observed 4 (or 13) native 0.1-ps frames of measurements (plus
regional context for regional arms), exactly as each generator was trained. No
temperature, age, absolute time or other covariate is added.

## Methods and baselines

Each panel window gets 32 generated 6-ps paths from its own history (`model`) and 32
from a uniformly chosen present-liquid test window of a different ancestor
(`shuffled`), with identical generator seeds, so they differ only in history.
Baselines: training climatology; persistence of the origin ordered flag; train mean
given the origin flag; ridge on origin qbar6/coherence (continuous persistence);
ridge on the four observed frames.

**Crystalline mask.** Truth uses PTM and samples have no coordinates, so the
historical comparison was asymmetric. Primary: the frozen train logistic
measurement probe (p >= 0.5) applied to MD and samples alike. Also reported:
`historical` (PTM truth, probe samples) and `unmasked`. A PTM-equivalent mask for
samples is not feasible without decoded coordinates.

## Metrics

Definitions in [docs/metrics/ni_preordering.md](../../docs/metrics/ni_preordering.md):
per-window occupancy at 1/3/6 ps (mean, MSE, skill vs every baseline, Pearson
correlation predicted vs actual overall and stratified by origin ordered state);
P(ordered at origin+tau | origin state) for tau = 0.1..6 ps, stationary
P(ordered at t+lag | ordered at t), origin-anchored qbar6 and coherence
autocorrelation curves and standardized autocovariances, MD vs model vs shuffled with
bootstrap bands; complete-episode dwell distributions (censored episodes excluded),
full survival curves and W1 vs MD; all at q = 0.7/0.8/0.9 and the three masks.

Nucleation: the 19,800-row 32/64-atom assay (19,652 unique states), leads 1/3/6 ps,
the frozen CatBoost contract of `ni_phase_sim.births` fitted on train ancestry.
Spaces: observed history; observed ordering (last four frames of qbar6/coherence,
probe and flag); generated ordering (per horizon occupancy, longest run, ever-ordered
fraction, crystalline-entry fraction, endpoint mean/std, path mean of
qbar6/coherence); history + generated; history + shuffled generated (same role).

**Not included: the same features from actual MD futures for birth states.** The
assay stores only four observed frames per state; actual futures would require new
MD measurement, and they overlap the birth window itself, so they would be an
oracle ceiling, not a comparable predictor. The observed-ordering space is the
realizable MD counterpart. See open questions.

## Compute estimate

Generation, per arm: 2,522 windows x 2 histories x 32 paths x 60 frames, about 34% of
one October 18 full-test evaluation (14,880 windows x 32). Birth arms add 19,652
states x 2 x 32, about 2.6 such evaluations, plus 5 spaces x 2 tasks x 3 leads
CatBoost fits per arm on CPU. 33 arms in total (12 with births). The config budgets a
10-hour detached queue with 4 GPU workers (RTX6000PRO/A100/A40/L40S); every stage
is checkpointed and resumable. Scoring and the comparison are CPU-only, minutes.

## Run (on a node that mounts /store)

The queue freezes a source bundle including `machine.local.yaml`, so run from a
checkout that has it (the main checkout after merging this branch, or copy the file
into the worktree). Environment `pointnet-torch214`.

```bash
conda activate pointnet-torch214
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # e3nn constants under torch 2.14, as in the other Ni queues
CFG=configs/ni_latent_sim/preordering_20261023.json
# 1. Freeze the outcome-blind panel, donors and thresholds (CPU, checks q=0.8 against the frozen diagnostic)
python -m src.research.ni_preordering.queue reference --config $CFG
# 2. Detached generation/scoring/birth queue
python -m src.research.ni_preordering.queue launch --config $CFG
# 3. (Re)build the comparison from whatever stages completed
python -m src.research.ni_preordering.queue compare --config $CFG
```

Outputs: `output/ni_preordering/conditional-20261023-v1/` (linked to STORE):
`analyses/comparison/README.md` (verdict and birth tables), `results.json`,
`tables/{occupancy,memory,dwell,values,verdict,births}.csv`, `plots/memory.png`;
per-arm receipts in `analyses/<arm>/technical/`. This is a frozen-checkpoint
evaluation: it stays local and creates no W&B runs.

## Later: spatial phase

The current generators predict one central neighborhood's measurements. Whether
pre-ordered regions are generated in the right **places** (spatial correlation of
ordering, cluster growth toward a nucleus) needs a multi-centre generator that
jointly samples neighboring centres; no such model exists yet. That phase should
reuse these definitions and baselines with a spatial shuffled-history control.

## Open questions

1. Should actual-MD future ordering features be measured for the birth states as an
   oracle ceiling (needs new MD measurement of 19,652 states)?
2. The memory margin of 0.05 is a judgment call; it is frozen here, but the raw
   gap and its interval are reported so another margin can be read off.
3. Shuffled donors are not regime-matched, because regime was assigned from
   futures; a temperature-matched donor control would need temperature metadata,
   which may be used for matching but not as an input.
4. The probe mask inherits the probe's errors (it under-calls crystalline entries
   relative to PTM); `historical` and `unmasked` rows bound that effect.
