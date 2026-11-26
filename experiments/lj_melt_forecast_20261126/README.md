# Can a stochastic latent forecast reproduce the spread of futures during LJ freezing?

Ten independently prepared unseeded LJ melts at 0.55 furnish four launch windows each. Eight parents supply training data and two measure forecast error. The held-out illustration is fixed to row 38, parent 8 at nominal launch age 70 τ. The evaluation seed, branch indices, spatial plane and latent scaling rule were declared before model evaluation.

The M4 encoder takes five successive atom-position frames averaged over trailing 0.2 τ windows, their corresponding cage variances and four-direction compliance measured at launch. The latter is reused across the five history encodings. Source identity, labels, thermodynamic conditions and explicit times are excluded. Two atom message-passing layers have radius 1.8 σ with up to 20 neighbors. The periodic 8³ grid gathers up to 48 atoms within radius 3.2 σ. The predictor receives the launch latent and the previous four scalar latent frames for memory initialization. Training uses decoded physical fields, deterministic EMA future-frame latents (instantaneous positions, no auxiliary inputs), and the launch JVP tangent response.

All arms use seed 42, 20 epochs of 16 optimizer updates, 4 model and 4 sampled MD branches, eight rollout steps and a final-epoch checkpoint. Batch size 2 limits higher-order gradient memory. Steps 25–160 ramp the VIB penalty. The three coefficients are 0.003, 0.03 and 0.3. This is a small parent-level comparison with one fit per coefficient.

Each final checkpoint generates 32 forecasts through 4.8 τ. The frame comparison uses branch 0 in each ensemble on the same XY plane at index 4. The last four frames extrapolate beyond the training loss horizon of 3.2 τ. A train-only ridge readout maps the scalar grid state to core mass. The matched rate plot compares forecast error in shared physical field space and displays median density predictions on identical axes and train-fitted limits.

The historical illustration at start 29 uses the atom slice and four branch paths embedded in the original TeX. The figure separately identifies the two author-supplied final masses. The original Zarr was unavailable at the supplied path and at the cluster dataset root.

[Simulation collections](../../docs/simulations/lj_melt_20261126.md) · [Study parameters](../../configs/training/rmwm_lj3d_melt_rates.yaml) · [Metric definitions](../../docs/metrics/lj_melt_forecast.md)

```bash
study=configs/training/rmwm_lj3d_melt_rates.yaml
out=output/rate_memory_wm/lj-fates-20261126
python -m src.training_methods.rate_memory_wm.melt_study freeze --config "$study"
for beta in 0.003 0.03 0.3; do
  python -m src.training_methods.rate_memory_wm.melt_study fit --config "$out/technical/beta-$beta.json"
  python -m src.training_methods.rate_memory_wm.eval.melt_forecast evaluate --config "$study" --beta "$beta"
done
python -m src.training_methods.rate_memory_wm.eval.melt_forecast compare --config "$study"
```

Outputs are in `output/rate_memory_wm/lj-fates-20261126/`. The independent batch job IDs and local training histories are retained under the study and each arm's technical directory.

## Findings

At 0.78 the four matched reference liquids reached a maximum soft core mass of 4.86 during 400 τ per cell. Lowering the production thermostat to 0.55 produced a tracked persistent cluster. Its mass was 202.70 at 72.8 τ and 259.37 at 79.6 τ. At the final time, polyhedral template matching identified 68 FCC, 41 HCP and 17 BCC atoms among 229 tracked atoms with core weight at least 0.5. The other 103 missed these templates at the fixed RMSD cutoff of 0.10. Continuous soft mass and thresholded atom count are distinct observables.

Across eight held-out starts the physical-field energy scores at 0.43, 7.62 and 13.12 bits per node were 0.6630, 0.7066 and 0.6958. The strongest penalty gave the lowest score on each test parent. The three fitted models all suppressed spatial contrast in the conditional median density map of start 38. At 4.8 τ the across-pixel standard deviation was 0.00443 in MD and 0.00105–0.00213 in the three forecasts. This experiment does not resolve a marginal benefit for each extra bit.

At start 38 the core-mass median and 10th–90th percentiles were 69.0 [52.2, 83.0] at 4.8 τ. The prespecified scalar ridge readout of the medium-rate forecast produced 382,345 [181,362, 556,749]. Applied to encoded MD it gave 48.0 [36.5, 61.8]. The two ensembles were on incompatible scales. The train-selected latent channel had across-pixel standard deviation 0.018 in the final MD slice and 5.47 in the model slice. All maps use the same training color limits. MD future targets use instantaneous positions and the EMA encoder without launch auxiliary observations.

As a **post hoc diagnostic**, the repository's standard two-output attention probe was trained on the 32 train launch states for its preset 200 updates. The world model and evaluation branches remained frozen. The native readout produced 1,545 [706, 3,031] at the same endpoint. Applied to the encoded MD futures it gave 306.5 [306.0, 306.9]. Its test launch core-mass R² was −0.082, and the predicted mass carried substantial readout error already on MD. Forecast mass is unsuitable for interpretation as a measured nucleus size here.

```bash
python -m src.training_methods.rate_memory_wm.eval.melt_readout --config configs/training/rmwm_lj3d_melt_rates.yaml
```

## Where is precursor order visible in the frozen representation?

The [layer analysis](../../output/rate_memory_wm/lj-fates-20261126/analyses/prestructure-layers/README.md) compares observed melt frames before the bottleneck, at its posterior mean and after one stochastic draw. Native single-channel and train-fitted multichannel maps use the same grid as the MD reference. The tracked embryo supplies a separate atom-identity localization check.
