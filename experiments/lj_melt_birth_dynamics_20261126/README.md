# Generating a persistent crystal nucleus from an unseeded Lennard–Jones melt

The short-window simulator crossed a soft core mass of 200 in 114 of 128 continuations of historical liquid 0. Every excursion ended too soon. Across the 256 branches actually used for its fit, only three future frames exceeded 200 and no branch held that mass for six frames. The new full histories provide 19 independently observed training births and 13 full-length training histories without a confirmed birth. Eight of the 19 births were confirmed by 79.6 LJ time units.

## Cohorts and observables

Train on four independently seeded shards of eight liquids each. The first test release has another 16 independent liquids. A separate confirmation release has 16 further parents. All 64 trajectories ran to 119.6 at the same native cadence of 0.4, irrespective of outcome. The older four illustrated liquids run to 79.6 and serve as descriptive launch examples. In MD assign an event to the largest connected component at the first six consecutive frames with soft core mass above 200, net growth from first to last, and at least half of the smaller membership shared by atom ID at every adjacent frame. Confirmation is 2.0 LJ units after that window starts. The threshold is an evaluation convention of these frozen histories.

[Simulations and ancestry](../../docs/simulations/lj_birth_fixed_20261126.md) · [Short-window coverage audit](../../output/rate_memory_wm/lj-birth-dynamics-20261126/technical/short-training-audit.json)

## Bottleneck-only experiment

Freeze the prior 60-epoch bottleneck and encode each instantaneous frame separately. Form 48 summaries from the mean, spread and upper tail of the 16 local invariants on the grid. Six whitened components fitted exclusively on train capture 92.2% of this summary variance. The stochastic transition advances these six coordinates over eight-frame blocks using local training windows and Gaussian noise. Its only launch input is the projected bottleneck from the initial geometry. Native masses enter a separately fitted train-only readout, applied after the latent path is complete. This projection discards the locations of structures within the cell.

On actual encoded MD frames from the 16 confirmation parents, the mass readout has Pearson r = 0.786 and mean absolute error 59.5. It detects all 11 native mass-duration events, with one extra event among the five remaining parents. A free run from frame zero gives a mass-duration event by 79.6 in 41.6% of draws (MD 2/16), and by 119.6 in 64.0% (MD 11/16). It puts too much probability on early events even where its final ensemble frequency approaches the observed fraction. Across the full time axis its integrated Brier score is 0.111 compared with 0.084 for time-dependent training incidence. Both the readout and autonomous experiment measure a sustained increase of decoded mass; neither reconstructs membership or tests connectedness. The MD mass-only classifications coincide with its atom-ID classifications on these 16 parents at both endpoints.

[Bottleneck experiment](LATENT_ONLY.md) · [Latent trajectories and readouts](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/latent-only/plots/autonomous-bottleneck.png) · [Results by cohort](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/latent-only/tables/cohorts.csv) · [Frozen protocol](../../configs/training/rmwm_lj3d_latent_only.yaml) · [Checkpoint and training coverage](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/latent-only/technical/fit.json)

## Autonomous component dynamics

Initialize each path using the observed component core and precursor mass, whole-cell order totals, component member count, their local component map, and the amplitude of the last degree-six bottleneck multiplet from the initial geometry. Only this local amplitude uses the old encoder. The global stochastic size process conditions on five evolving physical variables and their change over eight frames. Jointly sample the next eight increments using the 64 closest train windows, at most four per train parent, with Gaussian innovations and train-only standardized features. All simulations evolve from their own frame zero without later reference frames or explicit clock/thermostat covariates.

The first allocation head permitted unrestricted sampling into voxels. It produced a selected birth with 665 members in a single voxel, despite normal occupancy near six at an MD birth. This flaw was discovered after examining the original test series. The final head fixes one slot per initial particle and trains two local conditional probabilities on follow-up memberships of train atoms, one for retaining an existing member and one for recruiting another. The learned count and the stochastic ranking determine which slots are active each step. One particle can occupy its slot once. A mass-conserving local head then assigns ordered mass to occupied voxels. The spatial readout has 24 fixed epochs and uses the final checkpoint. The fresh confirmation parents were prepared separately, and their outcomes stayed concealed until this variant and its training budget were frozen.

| Cohort and endpoint in LJ time | Native atom-ID events | Finite-site model events, averaged over 128 paths per parent | Empirical train frequency |
| --- | ---: | ---: | ---: |
| First 16 test parents at 79.6 | 7/16 (43.8%) | 15.8% | 25.0% |
| First 16 test parents at 119.6 | 14/16 (87.5%) | 69.2% | 59.4% |
| 16 confirmation parents at 79.6 | 2/16 (12.5%) | 15.7% | 25.0% |
| 16 confirmation parents at 119.6 | 11/16 (68.8%) | 72.1% | 59.4% |

For the previously illustrated cell 0 the final model generates sustained slot growth in 25/128 draws, versus 0/128 mass-duration successes for the old short-trained model. The new model's integrated Brier score on the confirmation cohort is 0.0746 versus 0.0836 for the unconditional training incidence. The paired bootstrap interval for the difference across 16 parents is −0.0166 to −0.0014. On the first test cohort the corresponding scores are 0.1185 and 0.1189 with a difference interval spanning zero. The mean model probability only ranges from 0.648 to 0.805 across confirmation parents at the final horizon. Each parent has one MD outcome, so the comparisons support limited conclusions about individual starts.

No simulated voxel exceeded its launch capacity. Across native positive confirmation windows the mean peak occupancy is 6.59 particles, compared with 6.57 in qualifying simulations. Effective core support at onset is 101 versus 118 voxels. Adjacent core maps have Pearson r = 0.875 in MD and 0.997 in simulation. Normalized change of voxel membership counts per step is 0.168 versus 0.083. The degree-six launch amplitude only enters the local allocation head; the global size head uses physical masses and counts. Its stationary slots and global size can produce persistent mass without a moving, connected atomic cluster. The MD criterion uses real atom IDs and the finite-site model uses synthetic slot IDs.

[Frozen size and first spatial model](../../configs/training/rmwm_lj3d_birth_dynamics.yaml) · [Frozen finite-site recipe](../../configs/training/rmwm_lj3d_birth_sites.yaml) · [Test scores](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/finite-site/tables/endpoints.csv) · [Parent scores](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/finite-site/tables/parents.csv) · [Core maps](../../output/rate_memory_wm/lj-birth-dynamics-20261126/plots/birth-structure.pdf)

## Atomistic force-supervised control

An atomistic model fits a radial force table to the exact LJ force at pair distances from short training geometries and propagates positions and velocities under independent Langevin noise. This control has access to the force law through strong supervision. Nucleation emerges during propagation and is confirmed using the identical MD criterion on moving atoms. It gives 13/16 births in the first test cohort by 119.6, versus 14/16 for MD. Eleven pairs contain an event under both models. The median observed onset is 85.2 under this control and 79.4 in MD. Historical liquid 0 gives 4/8 events by 79.6. The spatial snapshot example selects its first successful draw by index. Timing, location and final mass differ between individual draws from the same starting phase-space point.

[Control protocol and results](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/atomistic-pair-surrogate/README.md) · [Matched atom trajectories](../../output/rate_memory_wm/lj-birth-dynamics-20261126/analyses/atomistic-pair-surrogate/plots/paired-atoms.png)

## Implication for a spatial latent simulator

The reduced bottleneck can express sustained mass, but its early cumulative incidence is too large and its pooled state discards location. The physical-field variant times events better on the separate confirmation series while its local maps change too slowly. A next spatial latent transition can keep the encoder fixed, retain the 8³ arrangement of local channels, and condition on recent local change. Train stochastic sequences on full histories, including melts that stay liquid, with a multi-step probabilistic loss on local encoded fields. Compare free runs from a single liquid against independent MD at both endpoints. Use readouts fitted only on training data to evaluate mass and local order, and separately measure cluster connectivity, persistence and spatial change at onset. The current runs do not establish whether such a transition captures atomic membership.

## Reproduction

Use the pointnet-torch214 environment. Generate the two releases as recorded in the simulation document. Extract maps separately for each source from its history, then fit the stochastic size and spatial dynamics on the four training shards. The direct outputs retain the earlier unlimited-allocation experiment and single-step ablation.

```bash
python -m src.training_methods.rate_memory_wm.eval.melt_component_fields --history PATH_TO_HISTORY_H5 --output output/rate_memory_wm/lj-birth-dynamics-20261126/technical/fields/SHARD.npz
python -m src.training_methods.rate_memory_wm.melt_birth_dynamics
python -m src.training_methods.rate_memory_wm.melt_birth_sites
for shard in historical test-00 test-01 confirm-00 confirm-01; do
  python -m src.training_methods.rate_memory_wm.eval.melt_birth_sites --shard "$shard"
done
python -m src.training_methods.rate_memory_wm.eval.melt_birth_sites_report
```
