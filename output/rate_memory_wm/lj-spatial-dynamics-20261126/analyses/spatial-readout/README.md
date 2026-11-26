# Frozen local readout on true MD frames

The readout receives the frozen posterior of the same instantaneous atomic geometry in every frame. It uses 12 scalars and four multiplet norms on the periodic 8³ grid, applies three periodic convolution layers and conditions their outputs on two learned spatial moments. All supervised targets, input/output scales and 20 training epochs used the 96 training parent histories. Input coordinates are instantaneous. Reference connectivity, soft masses and occupancies use the native smoothed MD geometry.

The 32 primary held-out paths yield 24 correctly identified births, 0 missed births and 0 false positives through 119.6 LJ units, compared with the native mobile-atom-ID criterion. The mean per-parent MAE of connected core mass is 15.27, and mean within-parent mass correlation is 0.985. At native birth the mean spatial core correlation is 0.872 and the half-box-shift control gives 0.027. These local estimates use 24 of 24 native windows with nonempty decoded maps in all six frames.

The figure takes the first native positive parent in shard and cell order (holdout-00, cell 0), uses the same periodic coordinates and the same actual MD times for both rows. Colors are xy projections of core mass. The upper limit 17.824 is the training-only 99th percentile over projected columns in six-frame windows starting at native onset. The bottom map row shows the periodic connected component selected from the decoded field. The mass history is decoded frame by frame.

[Readout reconstructions](plots/true-encoded-md.png) · [Cohort summary and endpoint confusion matrices](technical/summary.json)
