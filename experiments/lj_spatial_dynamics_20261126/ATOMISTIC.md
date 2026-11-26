# Learning atomistic interactions and testing crystal nucleation from a melt

Two independent scientific fits use a central radial pair model and a periodic Langevin integrator. Both fits use 32 parents from the original training release and none of the prospective reference parents. The radial model has 1,025 free coefficients of a linear spline in squared distance over the interval from zero to the common cutoff. A single regularized solve penalizes second differences of neighboring coefficients. Pairwise calculations depend only on relative geometry and use a fixed cutoff. The learned force uses no explicit temperature, simulation age, birth label, initial cluster mask or analytical LJ pair function. The native integration algorithm and thermostat settings are shared physics assumptions.

**Force matching.** Recompute the simulator's total Cartesian force on each atom at four archived training frames (0, 25, 100 and 250). The fit sees aggregate forces, never individual pair coefficients or energies. Across 128 configurations, 786,427 unsaturated vector components enter the fit. [Configuration](../../configs/training/lj3d_total_force_match_20261126.yaml).

**Coordinate matching.** At the same train geometries, observe three consecutive float64 configurations of a new microcanonical Verlet trajectory at step 0.004. Each input archive contains only positions, box, atom IDs, observation indices and timestep. Minimum-image step differences give the second coordinate increment. Its denominator is the squared timestep. The regression predicts the next position assuming a central pair interaction. Rounding the three frames to float16 produces an equivalent acceleration RMSE of 227.3. The high-precision native microtrajectories are required for this experiment. [Configuration](../../configs/training/lj3d_coordinate_match_20261126.yaml).

**Prospective birth tests.** For 32 independent, 2,048-atom parent melts, four native and four learned branches start with the same exact positions/velocities and separate thermostat noises. For the size-transfer study, apply the same coefficients unchanged to 16 new independent, 4,000-atom parents with two draws per arm. Each trajectory reaches 119.6 LJ units and uses the same atom-ID continuity and sustained-growth rule. Report time of birth, calibrated distribution, signed growth, and local shape/ordering of new nuclei, with independent native repeats for comparison. Parent-resampling intervals preserve correlated draws and frames. Fixed margins and a within-parent permutation check guard against declaring success from incidence alone. [Size transfer](../../configs/analysis/lj_force_match_transfer_20261126.yaml) · [Acceptance contract](../../configs/analysis/lj_learned_atomistic_acceptance_20261126.yaml) · [Metric definitions](../../docs/metrics/lj_total_force_match.md).

**Subcritical fate test.** Fresh native simulations identify the first spontaneous cluster within each of two size bands. Eight coordinate-model continuations and eight native continuations start from each exact anchor. The tracked descendant is the connected ordered component retaining the largest count of initial member atoms. Compute relative core-mass change and ID retention, including trajectories where the descendant disappears. [Protocol](../../configs/analysis/lj_coordinate_dissolution_20261126.yaml) · [Fate metrics](../../docs/metrics/lj_coordinate_fate.md).

## First prospective results

| Cohort and fitted signal | ID-confirmed births, model / MD | Median onset, model / MD | Time-integrated fair Brier, model / native | Core-mass CRPS, model / native | Prespecified composite |
|---|---:|---:|---:|---:|---|
| 2,048 atoms, total atom forces | 94/128 / 100/128 | 88.2 / 87.2 | 0.0894 / 0.0898 | 83.90 / 80.32 | Passed all 12 checks |
| 2,048 atoms, three positions | 97/128 / 100/128 | 93.6 / 87.2 | 0.1207 / 0.0898 | 97.57 / 80.32 | Failed both integrated score margins and the identity-overlap permutation test |
| 4,000 atoms, total atom forces | 29/32 / 32/32 | 95.6 / 86.6 | 0.0796 / 0.0748 | 63.57 / 68.72 | Maximum cumulative incidence difference 0.313 exceeded 0.20 |
| 4,000 atoms, three positions | 29/32 / 32/32 | 82.0 / 86.6 | 0.0636 / 0.0748 | 55.61 / 68.72 | Passed all 11 checks |

At 2,048 atoms the holdout force RMSE relative to the native Cartesian force RMS was 0.0161% for force matching and 0.0172% for coordinate matching. These are 96 configurations, nested within 32 independent parents. At 4,000 atoms the corresponding errors were 0.0173% and 0.0225% (48 configurations within 16 new parents). Similar local force errors can coexist with noticeably different ensemble time-course scores at limited sample sizes.

[Force-matched atomic comparison](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/force-matched/plots/atoms-and-kinetics.png) · [Coordinate-matched atomic comparison](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/plots/atoms-and-kinetics.png) · [Registered definitions](../../docs/metrics/lj_total_force_match.md)

## Fate of subcritical nuclei

The coordinate-only interaction passed all 13 predetermined checks in each size band (32 eligible small and 30 medium parent nuclei). At +12.8 LJ units, 26.2% of the small learned descendants had less core mass than at launch, versus 32.8% in native MD. Loss of more than half the mass occurred in 7.8% and 11.3% respectively, while 52.3% and 51.6% grew by more than half. Mean retained original membership was 48.9% versus 48.8%. For medium nuclei, 9.2% of modeled and 8.8% of native descendants had shrunk; 67.5% and 62.9% grew by more than half, and average original-atom retention was 71.2% and 70.4%.

The side-by-side atom illustration uses the first eligible test parent. Within each simulation method it shows the smallest and largest final descendant from eight runs. The ensemble estimates include every eligible anchor and every branch. The further test of the force-matched model uses the same pre-existing thresholds and all 62 anchors, with new random streams. It was commissioned after native examples were available; the coefficients were fitted before any prospective outcomes. [All coordinate-only fates](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/fates/tables/outcomes.csv) · [Fate distributions](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/fates/plots/descendant-fates.png) · [Atom-resolved small nucleus](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/fates/plots/small-atom-fates.png).

The supplemental total-force fit also passed 13/13 criteria in both bands. At 12.8 LJ units it predicted, respectively for small/medium, any shrinkage in 27.7%/10.0%, more-than-half mass loss in 9.4%/0.0%, over-half growth in 52.0%/58.8%, and initial-atom retention of 49.0%/70.6%. [Total-force outcomes](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/force-matched/fates/tables/outcomes.csv) · [Atom-resolved fate illustration](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/force-matched/fates/plots/small-atom-fates.png).

## Independent replications

The prespecified 2,048-atom replication uses 32 additional parent melts, four independent native and four modeled continuations from each launch. Results are reported separately for both prospective cohorts and pooled with equal weights for all 64 parents. The final 4,000-atom replication uses 24 additional parents with four independent draws per arm. The original 16-parent two-draw transfer result remains separate. Neither replication changes a fitted parameter or acceptance margin. [2,048-atom replication](../../configs/analysis/lj_atomistic_replication_20261126.yaml) · [4,000-atom replication](../../configs/analysis/lj_atomistic_replication_n4000_20261126.yaml).

On the independent 2,048-atom replication the total-force model passed all twelve checks. Native MD had 90 births in 128 draws and the model had 102. Both medians of observed onset were 87.8 LJ units. When pooling the two cohorts, 190/256 native and 196/256 model paths reached the confirmed event, with integrated fair Brier 0.0974 and 0.0930 and mass CRPS 86.55 and 82.98 respectively. The pooled test detected one discrepancy: median adjacent atom-ID overlap exceeded native by 0.00481 (two-sided within-parent permutation p=0.0005), within the practical margin 0.05 but significant after the prespecified multiplicity correction. The pooled composite therefore failed. [Replication](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/force-matched/replication/tables/acceptance.csv) · [Pooled comparison](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/force-matched/pooled-2048/tables/acceptance.csv).

The coordinate-only model passed all eleven checks on the independent 2,048-atom replication (94/128 births vs 90/128 native, median onset 89.2 vs 87.8). Pooled across 64 parents, incidence was 191/256 versus 190/256, with a maximum cumulative-incidence difference of 0.094. The integrated fair Brier was 0.1082 vs 0.0974 and core-mass CRPS 91.41 vs 86.55. Its sole pooled failure was the atom-ID overlap test (median difference +0.00487, permutation p=0.0005). [Coordinate replication](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/replication/tables/acceptance.csv) · [Pooled coordinate forecast](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/pooled-2048/tables/acceptance.csv).

On the independent 4,000-atom replication, the total-force fit passed all twelve checks. It produced 89 confirmed births in 96 draws, with median onset 86.4, compared with 92 births and median onset 87.0 in native MD. The maximum cumulative-incidence difference was 0.0625. The integrated fair Brier was 0.0826 versus the native reference of 0.0900, and mass CRPS was 75.02 versus 81.42. The smaller original 4,000-atom cohort exceeded the cumulative-incidence tolerance for this same model. [4,000-atom force replication](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/force-matched/replication-4000/tables/acceptance.csv) · [Matched atoms and timing](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/force-matched/replication-4000/plots/atoms-and-kinetics.png).

The coordinate-only fit passed all eleven checks on both 4,000-atom cohorts. In the 24-parent replication, the model produced 87 confirmed births in 96 draws, with median onset 86.4, compared with 92 and 87.0 in native MD. By time 79.6 the confirmed event fraction was 32.3% in both arms. The maximum cumulative-incidence difference was 0.0833, the integrated fair Brier was 0.0783 versus 0.0900, and core-mass CRPS was 71.80 versus 81.42. The models received the full initial phase space and share prior knowledge of central forces, periodic geometry, the cutoff and the thermostat. These matched-melt experiments establish their performance for this specific liquid, density and quench. [4,000-atom coordinate replication](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/replication-4000/tables/acceptance.csv) · [Matched atoms and timing](../../output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/coordinate-matched/replication-4000/plots/atoms-and-kinetics.png).

## Birth prediction from the individual initial liquid

For 64 prospective 2,048-atom parent melts, the integrated fair Brier advantage of launching from the correct parent relative to all other parents in the same cohort was −0.0009 (95% CI −0.0078 to +0.0056) for force matching and −0.0104 (−0.0186 to −0.0024) for coordinate matching. An independent split of native MD branches gave −0.0058 (−0.0175 to +0.0054). The finite four-branch model probabilities scored worse than a fixed train-only event-by-age curve. The first 4,000-atom cohort showed a nominal positive coordinate-model assignment test that did not replicate. Models can reproduce ensemble birth kinetics while their forecasts from individual liquid launches have little measured additional information on these cohorts. [Full conditional forecast audit](../../output/rate_memory_wm/lj-melt-launch-specificity-20261126/analyses/atomistic/README.md).

## Reproduction

Use the pointnet-torch214 environment and a CUDA worker for the following steps. Raw native reference simulations and restarts must be present before autonomous rollouts. The single direct fit and all diagnostic choices are frozen before reading new outcomes. Associated evaluations update the training run's existing W&B ID.

```bash
model=src.training_methods.rate_memory_wm.lj_force_match
python -m "$model" fit
python -m "$model" measure --coordinate
python -m "$model" fit --coordinate
for trainer in "" "--coordinate"; do
    for size in "" "--transfer"; do
        draws=4
        if [ -n "$size" ]; then draws=2; fi
        for shard in test-00 test-01 test-02 test-03; do
            python -m "$model" audit $trainer $size --shard "$shard"
            for ((draw=0; draw<draws; draw++)); do
                python -m "$model" rollout $trainer $size --shard "$shard" --draw "$draw"
            done
        done
        python -m "$model" report $trainer $size
        python -m src.training_methods.rate_memory_wm.eval.atomistic_example $trainer $size
    done
done
for shard in test-00 test-01 test-02 test-03; do
    python -m src.training_methods.rate_memory_wm.envs.coordinate_fates --shard "$shard"
done
python -m src.training_methods.rate_memory_wm.eval.coordinate_fates
```

The replication entry point is `src.training_methods.rate_memory_wm.eval.atomistic_replication`. Use its `audit`, `rollout` and `report` stages with the same shard/draw flags. The 2,048-atom replication has test-00 through test-03. Add `--large` for test-00 through test-05 of the 4,000-atom replication. Each replication arm has four draws per parent, regardless of size. For a supplementary total-force subcritical-fate run, pass `--config configs/analysis/lj_total_force_dissolution_20261126.yaml` to both fate modules. To render the atom-resolved smallest and largest final descendants of the first eligible parent in each size band, run `python -m src.training_methods.rate_memory_wm.eval.atomistic_fate_figure` with the corresponding fate config.
