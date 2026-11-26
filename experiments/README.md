# Scientific research

- [Ni trajectory validation](ni_latent_validation_20261018/README.md): longer fixed budgets, 16/28-source contrasts, physically constrained measurements and native SelfTICA/FMRC diagnostics.

- [Ni latent trajectory methods](ni_latent_flow_20261018/README.md): LaM-SLidE trajectory core, SelfTICA/FMRC temporal representations and explicitly labeled memory/robustness adaptations.

- [Dense Ni phase-space and tangent prediction](ni_phase_sim_20261013/README.md): direct atomic dynamics versus learned latent evolution and physical/latent derivative supervision.

Use the [evidence summary](../docs/encoder_research/evidence.md) to understand the accumulated findings, [methods](../docs/encoder_research/methods.md) to interpret the outstanding questions, and the [experiment plan](../docs/encoder_research/experiment_plan.md) to choose the next discriminating work.

**Review date:** 11 October 2026. A dated directory names a study; it does not certify that every proposed arm completed or that its data remain available.

## Research questions and source protocols

| Question | Consolidated evidence | Detailed entry points |
| --- | --- | --- |
| What do motif benchmarks and early theory establish? | [Motifs and theory](../docs/encoder_research/evidence.md#motif-and-theory) | [Manuscript](../paper/main.tex) · [GeoFrame evolution](geoframe_evolution_20260923/README.md) |
| What structure does an exported representation retain? | [Representations](../docs/encoder_research/evidence.md#representations) | [Encoder quality](encoder_quality_20260926/RESULTS.md) · [Mechanism study](encoder_mechanisms_20260926/COMPLETED-RESULTS.md) |
| What do history and surrounding observations add? | [Memory and context](../docs/encoder_research/evidence.md#memory-and-context) | [Early embedding forecasts](embedding_forecast_20260911/README.md) · [Predictive memory](predictive_memory_20260917/README.md) |
| Does alignment or clustering remove useful liquid structure? | [Alignment and partitions](../docs/encoder_research/evidence.md#alignment-and-partitions) | [Spatial VICReg](spatial_vicreg_bias_20260929/RESULTS.md) · [Liquid predictability](liquid_predictability_20260928/README.md) |
| Are we predicting arrival, local birth, persistence or fate? | [Birth and fate](../docs/encoder_research/evidence.md#birth-and-fate) | [Birth-history study](birth_prediction_20260930/README.md) · [Structural response / appearance](structural_response_20261007/README.md) · [Canonical birth contract](../docs/datasets/nuclei_birth.md) |
| What physical information does response supervision add? | [Simulator response](../docs/encoder_research/evidence.md#simulator-response) | [Response atlas](response_atlas_20261001/README.md) · [Local response](local_response_20261003/README.md) · [Continuous motion](continuous_motion_20261006/README.md) |
| How well do Ni compressed models describe future observations? | [Nickel dynamics](../docs/encoder_research/evidence.md#nickel-dynamics) | [Ni response](ni_response_20261009/README.md) · [Ni latent simulator](ni_latent_sim_20261010/README.md) |
| Does the frozen model reproduce how LJ nucleation changes with bath temperature? | [Matched quench at 0.50, 0.55 and 0.60](lj_temperature_transfer_20261126/README.md) | [Frozen contrasts and post-exposure restart](lj_temperature_transfer_20261126/PROTOCOL.md) |
| Does the first-birth forecast depend on the specific unseeded melt? | [Correct launch, foreign launch, population incidence and birth-site controls](lj_melt_launch_specificity_20261126/README.md) | [Frozen forecasts](lj_spatial_dynamics_20261126/README.md) |
| Can learned dynamics reproduce the time, geometry and fate of spontaneous LJ nuclei? | [Free spatial trajectories, atomic models and size transfer](lj_spatial_dynamics_20261126/README.md) | [Prospective spatial protocol](lj_spatial_dynamics_20261126/PROTOCOL.md) |
| Can a simulator generate a persistent LJ nucleus from an unseeded melt? | [Atomistic, bottleneck and finite-site forecasts](lj_melt_birth_dynamics_20261126/README.md) | [Earlier short-window comparison](lj_melt_transition_20261126/README.md) |

## Next work

The [E0–E9 plan](../docs/encoder_research/experiment_plan.md) begins with data/metric contracts, population accounting and frozen-model diagnostics. Model/loss updates and new physical shots depend on those findings. Proposed work remains distinct from completed evidence.

The bounded [Ni E0/E2/E3/E4 stage](ni_latent_sim_20261010/METHODS_DIAGNOSTICS.md) is now complete. Read its [findings and remaining questions](../docs/encoder_research/evidence.md#ni-methods-diagnostics) before selecting a training remedy; E1 and the other stages are not implied complete.

New birth studies use the consolidated 0.10-ps protocol; the native 0.30-ps protocol is separate. Historical Al64/source ancestry and retained historical results do not imply availability of the deleted original 0.75-ps production histories. Consult [DATASETS.md](../DATASETS.md) before choosing inputs.

## Reproduction and result publication

[Maintained commands](../scripts/README.md) · [Scientific implementation](../src/research/README.md) · [Results system](../docs/research_results_system.md) · [Calculation contracts](../docs/metrics/) · [Research principles](../docs/encoder_research/principles.md)

Keep questions, protocols, findings and reproduction configurations here. Operational procedures and storage records belong in [docs](../docs/README.md); simulation campaigns and inventories have their [own catalogue](../docs/simulations/README.md).

<details>
<summary>Full study history and earlier reports</summary>

Use the [archive/source index](../docs/archive/README.md) or [generated study catalogue](../docs/encoder_research/studies.md). Original source paths and exported result definitions remain intact. Earlier negative results and superseded unrun proposals retain their different statuses.

</details>

- [Pre-ordered liquid conditional fidelity](ni_preordering_eval_20261023/README.md): conditional occupancy, memory, dwell, and continuous-order autocorrelation across Oct 18/19 frozen generators.
- [Ni history/context and dense-response comparisons](ni_ordering_flow_20261019/README.md).
