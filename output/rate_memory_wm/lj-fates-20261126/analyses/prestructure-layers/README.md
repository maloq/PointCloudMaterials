# Precursor order in the frozen LJ representation

Four independently prepared unseeded liquids cooled to reduced temperature 0.55 supply 200 observed frames each. The medium-penalty M4 model (β = 0.03) is frozen. Channel choices, ridge readouts and color scales use only the 32 shooting launch frames from eight separate training parents. No extrapolation from time zero enters these maps. This is a post hoc diagnostic.

| M4 output | Best native scalar | Best single invariant | Multichannel readout | Readout of consecutive changes | Tracked weight in top 52 readout nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encoder | 0.043 | 0.213 | 0.455 | 0.283 | 36.9% |
| Posterior mean | 0.016 | 0.211 | 0.418 | 0.198 | 32.0% |
| One posterior sample per frame | 0.010 | 0.010 | 0.011 | 0.006 | 9.5% |

The correlations compare spatial maps on all 512 nodes from time 0 through 23.2, first within each frame, then averaged within and across the four liquids. The two best deterministic invariant channels are the magnitudes of the second degree-six channel of their respective layer. Their early correlations characterize a visible but noisy single channel. The linear readout shifted by half a periodic box gives −0.054 for both deterministic layers. With instantaneous positions and the EMA weights used in future-frame targets, early readout correlations are 0.319, 0.305 and −0.004 respectively.

For the last column the reference is the precursor weight of the later embryo's traced atoms on the grid of cell 0. The 15 successive frames at 17.6 through 23.2 have positive tracked weight. A uniformly random ranking captures 10.16% in expectation. The earlier edge of this interval is the limit of retrospective atom tracking, not a physical onset criterion. Core mass crosses 200 in this liquid at 72.8. These observations establish sensitivity to local order present in the observed frame. They do not measure prospective detection time or forecast skill.

[Native channels (PDF)](plots/channels.pdf) · [Multichannel maps (PDF)](plots/readouts.pdf) · [All per-liquid results](tables/layer-scores.csv) · [Tracked-component results](tables/lineage-localization.csv) · [Metric definitions](tables/METRICS.md)

## Reproduction

Use the pointnet-torch214 environment and a CUDA device. Recover the long-history M4 launch inputs on an NVIDIA L40S with the cold collection's original recipe. The replay requires an unused output path and checks both the instantaneous and trailing-window mean positions against every saved float16 frame, as well as the final float32 positions and velocities. The four JVP directions per atom are fresh measurements with a separate fixed random seed. The original long MD saved no compliance. The analysis config resolves the four-history HDF5, shooting dataset, replay and checkpoint paths. For replay, use the source directory containing `history.h5`.

```bash
python -m src.training_methods.rate_memory_wm.eval.melt_replay "$cold_source_dir" "$new_replay_h5"
python -m src.training_methods.rate_memory_wm.eval.melt_replay "$cold_source_dir" "$new_replay_h5" --compliance
python -m src.training_methods.rate_memory_wm.eval.melt_layers m4
python -m src.training_methods.rate_memory_wm.eval.melt_layers ema
python -m src.training_methods.rate_memory_wm.eval.melt_layers report
```

The HDF5 replay and this analysis are packed together as `lj-prestructure-layers-20261126.tar.zst` on WORK next to the campaign archives. `technical` contains the replay jobs' logs, checkpoint identity, fit row IDs, selections and numerical slices. In the figures the same fixed XY plane passes through the reference atom's z-bin at 23.6. Contours use atom identities tracked backward from the confirmed nucleus and only guide interpretation of the displayed plane.
