# Ni pre-ordered liquid evaluation, October 23

Scientific recipe: [protocol](../experiments/ni_preordering_eval_20261023/README.md),
[configuration](../configs/ni_latent_sim/preordering_20261023.json),
[metrics](metrics/ni_preordering.md).

Evaluation only: frozen final checkpoints of the October 18 validation and
October 19 ordering studies; nothing is trained, selected or calibrated, and no
W&B run is created. `reference` freezes the outcome-blind panel, shuffled-history
donors and train-liquid thresholds in the cache and `technical/panel.json`.
`launch` freezes a source bundle and starts detached workers. Each arm has three
independently resumable stages with their own markers in
`analyses/<arm>/technical/`: `generate` (32 paths per panel window for own and
donor history; `partial.pt` checkpoints), `score` (sufficient per-window
statistics) and, for birth treatments, `births` (generated features for every
unique assay state, then the frozen CatBoost readouts). Failed stages leave
`*-failed.json` receipts after two attempts; missing seeds are listed, never
averaged as complete. `compare` rebuilds `analyses/comparison/` from whatever is
complete.

Output: `output/ni_preordering/conditional-20261023-v1`, linked to STORE. Generated
paths and statistics live in the IDS cache `ni-preordering/conditional-20261023-v1`.
Requires `/store` for the frozen plans, diagnostic and checkpoints; set
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` as for the other Ni queues.
