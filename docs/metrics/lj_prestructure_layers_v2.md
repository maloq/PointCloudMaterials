# Local LJ prestructure before and after the variational bottleneck

Each row in `layer-scores.csv` describes one of four separately prepared cold liquids, one encoding path, one stage and one time window. Native times are spaced by 0.4 LJ units. The early window includes 0 through 23.2, the full window 0 through 79.6. Average the four per-liquid results with equal weights. Frames of a liquid are correlated observations.

The spatial reference is the weighted mean of per-atom prestructure weight on each of the 512 periodic grid nodes. It uses the encoder's 48-neighbor cosine kernel of radius 3.2 σ and the trailing-window mean positions. The physical weight is (1 − core weight) × sigmoid((q̄₆ − 0.27) / 0.02). The distinct temporal target is the saved n_pre of the largest joint core/precursor component according to the producer. It has units of equivalent atoms.

The medium-penalty checkpoint supplies h (encoder), μ (posterior mean) and z (one posterior sample per observation). The M4 path uses smoothed positions, cage variance and four JVP compliance values per atom. The EMA path uses instantaneous saved positions with auxiliary inputs omitted, as in the future-frame training targets. Its z sample is a separate diagnostic of the noise distribution. The maps encode each observed frame independently.

Use the 32 shooting launch frames of eight training parents to select channel and orientation, fit the two regressions at each stage, and set display limits (1st and 99th percentiles). The invariant node features are native scalar channels followed by each orientational channel's Euclidean norm within each degree, using the repository's invariant-feature calculation. Average a channel's spatial Pearson correlation with the reference across train frames, choose the largest absolute average, and orient its sign accordingly. Each ridge standardizes features on train, leaves the intercept unpenalized, and uses α = 1 in summed squared-error units. The field regression uses all nodes and the mass regression uses spatial means and maxima. The long histories are independent of the shooting parents.

| Metric | Calculation |
| --- | --- |
| scalar_r, invariant_r | Mean of within-frame Pearson correlations across all 512 nodes for one train-selected scalar or one train-selected invariant channel, respectively |
| probe_r, shifted_r | Same correlation for the linear field readout and its control shifted periodically by half a box along x |
| field_increment_r | Within-frame spatial correlation of successive field changes (prediction versus MD), averaged over adjacent pairs within the window |
| field_mae, field_mean_baseline_mae | Mean absolute error over nodes and frames for the field regression or the constant training mean |
| mass_r, mass_increment_r | Temporal correlation of the fitted mass and observed mass, measured on levels or successive differences |
| mass_mae, constant_mass_mae | Temporal mean absolute error in equivalent atoms, for the mass readout or constant training mean |

In `lineage-localization.csv` the target is the same grid kernel applied to the MD weight restricted to the tracked component's atom IDs in cell 0. Rank the 512 nodes per frame by one native scalar, one invariant channel, or the multichannel linear readout. Sum the target weight captured in the top 52 nodes, divided by the sum on the whole grid. A uniformly random ranking has expected share 52/512. The early-window mean includes only frames with positive tracked weight. Report the first such frame and shares at 23.2 and 23.6 separately. Membership follows atom-ID overlap backward from the later confirmed nucleus. The line in the figures is the 0.12 contour of that restricted weight on one plane. It is a visualization convention. It does not define the onset of prestructure.

Version 2 uses the shared Verlet integrator after the spontaneous-birth generator update. Historical melt replay retains its original parameters. An independent end-to-end comparison reproduced all historical generator arrays and metadata exactly. The pre-pull source and registry for version 1 are archived in the 2026-11-26 birth-dynamics result bundle.

To export the current contract, run `python -m src.training_methods.rate_memory_wm.eval.melt_layers_report <source-analysis> <fresh-output>`. The source analysis supplies the m4 and EMA readouts measured by eval.melt_layers. The historical version 1 export uses its archived implementations and registry.
