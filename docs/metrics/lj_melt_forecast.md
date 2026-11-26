# LJ melt forecast

Each test start receives equal weight. Each has 32 independent MD continuations and 32 autonomous stochastic forecasts at 12 native horizons, spaced by 0.4 LJ time units. The last four horizons are beyond the eight-step training loss. Source IDs identify parent melts, and multiple starts within a parent are correlated.

| Column | Definition |
| --- | --- |
| beta | Final coefficient of the launch information penalty |
| rate_bits | Gaussian posterior KL to unit normal divided by ln(2), averaged over launch grid nodes and test starts, in bits per node. This is a variational rate estimate. |
| field_es | Two-sample energy score on the eight decoded physical fields. Train launch means and standard deviations standardize the target. Euclidean distance is divided by the square root of the feature count and raised to 0.85. Mean model-to-MD distance minus half the mean off-diagonal model-to-model distance. Joint path weight 0.6 and per-step weight 0.4. Lower is better. |
| median_mass_mae | Mean absolute difference between model and MD ensemble median core masses, in atom equivalents |
| md_width, wm_width | Average pointwise 90th minus 10th percentile of MD or predicted mass, in atom equivalents |
| md_coverage | Fraction of measured branch masses inside the model's pointwise 10–90% interval |
| n_test, n_sources | Number of test starts and independent test parents |

The core readout is a frozen ridge regression from spatial means and maxima of the scalar channels. It uses only MD futures of train parents, branches 0 and 1, all saved horizons. Feature means and variances and the intercept are fitted on those rows. Model trajectories use the same frozen readout. At launch the plot shows the observed common mass. Latent channels and plot limits are fixed on train launch frames. Rates quantify the variational encoder, and the physical score uses a shared target space for all three models.
