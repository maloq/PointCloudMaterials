# Autonomous trajectories of unseeded Lennard–Jones melts

[Six figures in one PDF](plots/lj-nucleation.pdf) · [Method, scientific findings and simulation command](../../../experiments/lj_spatial_dynamics_20261126/README.md) · [Data and archive records](../../../docs/simulations/lj_spatial_dynamics_20261126.md)

| View | What is compared |
| --- | --- |
| [MD and learned atomic trajectories from the same melt](analyses/force-matched/plots/atoms-and-kinetics.png) | Atom-resolved slices, time of birth and mass evolution |
| [MD, freely simulated bottleneck and encoded atomic simulation](analyses/prospective-spatial-comparison/plots/latent-slice-with-atoms.png) | Same XY plane and train-selected orientational coordinate under a shared color scale; ensemble core masses |
| [Animation of native MD beside the autonomous slow-field simulation](analyses/slow-field/plots/md-vs-slow-trajectory.mp4) | All 300 saved observations, with projected core density and the two branches’ mass histories |
| [Free slow coordinate and the encoded MD trajectory](analyses/slow-field/plots/slow-coordinate.png) | The same leading training-derived slow mode and plane for each process |
| [How one spontaneous nucleus grows or shrinks](analyses/native-fates/plots/native-growth-and-shrinkage.png) | Eight native futures with a single common initial atom set |
| [Fate of the same small nucleus in native MD and the learned model](analyses/force-matched/fates/plots/small-atom-fates.png) | Atom-resolved comparisons of low and high mass outcomes within each ensemble |
| [Correct launch versus a different nucleus of similar mass](analyses/fate-pairing/tables/pairing.csv) | Conditional distribution of growth, dissolution and signed mass change |
| [Prospective kinetic and morphological checks of the spatial simulators](analyses/prospective-spatial-comparison/tables/process_checks.csv) | All prespecified process criteria on a separate test cohort |
