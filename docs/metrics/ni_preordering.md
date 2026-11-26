# Ni pre-ordered liquid: conditional fidelity of generated trajectories

Frozen final checkpoints are evaluated without retraining, selection or calibration.
Panel: test windows whose origin is PTM-noncrystalline with crystalline fraction
<=0.05, hash-ranked up to 24 per ancestor/regime, independent of every future value.
Each window receives 32 neural paths from its own observed history (`model`) and 32
paths, with identical generator seeds, from the history of a uniformly chosen
present-liquid test window of a different ancestor (`shuffled`). Regime is not
matched because it was assigned from futures.

**Ordered liquid.** qbar6 and l6 coherence both above the train-liquid quantile q
(0.7/0.8/0.9; 0.8 reproduces the frozen October 18 diagnostic exactly) and not
crystalline. Crystalline masks: `probe` applies the frozen train logistic
measurement readout (p>=0.5) to MD and generated measurements alike (primary,
symmetric); `historical` uses PTM for MD and the probe for generated paths
(the asymmetric October 18/19 definition, kept for continuity); `unmasked` applies
no crystalline exclusion. PTM is unavailable for generated paths, which have no
coordinates.

**Occupancy.** Time fraction ordered over the first h future frames (1/3/6 ps),
averaged over samples. Baselines fitted on present-liquid training windows only:
`climatology` (train mean), `persistence` (origin flag 0/1), `conditional_flag`
(train mean given origin flag), `origin_values` (ridge, alpha 1, on the standardized
origin qbar6/coherence only: continuous persistence of the observed state) and
`history_regression` (ridge, alpha 1, on the four observed frames of standardized
qbar6/coherence, probe probabilities and flags). MSE averages windows within ancestor, then ancestors equally.
Skill = 1-MSE_method/MSE_reference on identical bootstrap draws. Correlation is
Pearson over window-pooled moments, overall and stratified by origin flag.

**Memory.** `anchored_ordered_probability`: P(ordered at lag tau | origin flag),
pooling windows inside each resampled ancestor set; MD has one path, generated
paths average 32 samples. `anchored_gap_mean`: mean over tau=0.1..6 ps of the
generated minus MD anchored curve, per stratum, paired. `transition_ordered_probability`:
P(ordered at t+lag | ordered at t) over future frames. `anchored_correlation`:
corr(origin value, value at tau) over all (window, sample) pairs, MD origin.
`standardized_autocovariance`: mean of z_t z_(t+lag) over future frames with
train-liquid mean/std.

**Dwell.** Complete episodes only: an episode continuing from an ordered origin or
still ordered at 6 ps is censored and excluded, never truncated. Reported: mean
complete-episode duration (ps), episodes per window, survival P(length>=L) (every
L=0.1..6 ps for the primary probe/0.8 definition; 0.2/0.5/1/2 ps otherwise), and
the W1 distance (frames) between pooled MD and generated length histograms
(point estimate). Windows with any nonfinite generated value make that method's
estimates undefined; no survivor-only averaging.

Treatment rows pool the fitted seeds' samples into one ensemble (equal weights);
seed rows are exported separately. All intervals: 1000 whole-ancestor bootstrap
draws, 95% percentile, shared across methods; no multiple-comparison correction.

**Verdict** (probe mask, each horizon; q=0.8 decides, q=0.7/0.9 are reported as
threshold sensitivity with the same rule): `conditional` if the lower skill
bound exceeds 0 against both climatology and shuffled history and the
origin-ordered memory-gap interval lies inside +/-0.05; `conditional_distorted_memory`
if the skills pass but the gap does not; `marginal_only` otherwise; `undefined`
when an interval is undefined. `beyond_simple_history` reports whether the lower
skill bound against history regression exceeds 0.

**Nucleus readouts.** Frozen ni_phase_sim.births CatBoost contract (600 iterations,
depth 4, logloss, no eval_set, row weights, train ancestry only) on the 19,800-row
32/64-atom 1/3/6-ps assay. Spaces: observed history; observed ordering (last four
frames of qbar6/coherence, probe probability, ordered flag); generated ordering
(per horizon: occupancy, mean longest run, fraction of samples ever ordered,
fraction with a 3-frame probe crystalline entry, endpoint mean/std and path mean of
qbar6/coherence); history plus generated ordering; history plus generated ordering
from another ancestor's history of the same role (dimension-matched control; test
histories never enter train-row features). Differences are left
minus right on identical test rows and source draws, seeds averaged. NLL/Brier are
primary; AP/AUROC are diagnostics and select nothing.
