# Loss of a spontaneously formed nucleus over 12.8 LJ time units

In native MD the descendant of a small nucleus fell below a soft core mass of 3 at least once in **55/256** branches. It remained below 3 for six consecutive saved frames in **6/256**, from three original liquids. Across all 496 native branches, at least one launch-member atom belonged to an organized component in every saved frame. This distinguishes a transient reduction in crystalline core mass from loss of the initial atoms’ organized environment.

| Starting core mass and event observed at least once | Native MD | Force-matched | Coordinate-matched |
|---|---:|---:|---:|
| Small [12, 35), core mass below 3 | 55/256 | 44/256 | 42/256 |
| Small, six consecutive frames below 3 | 6/256 | 3/256 | 6/256 |
| Small, zero launch-member IDs in any organized component | 0/256 | 0/256 | 0/256 |
| Medium [60, 100), core mass below 3 | 0/240 | 0/240 | 0/240 |
| Medium, six consecutive frames below 3 | 0/240 | 0/240 | 0/240 |
| Medium, zero launch-member IDs in any organized component | 0/240 | 0/240 | 0/240 |

One frame below 3 occurred in 18, 18 and 16 of the 32 small-nucleus parents in native, force- and coordinate-matched ensembles, respectively. For the sustained definition the corresponding counts were 3, 2 and 5. The native sustained fraction was 2.34%, with a parent-bootstrap 95% interval of 0.00–5.47%. The small number of liquid parents contributing the events limits the precision of model comparisons.

| Small-nucleus event | Force minus native, percentage points [95% CI] | Coordinate minus native, percentage points [95% CI] |
|---|---:|---:|
| Any frame below 3 | −4.30 [−11.33, +1.95] | −5.08 [−12.89, +2.34] |
| Six consecutive frames below 3 | −1.17 [−3.13, +0.39] | 0.00 [−2.34, +1.95] |

The 62 original anchors comprise 32 small and 30 medium nuclei from 32 independent liquids. Each anchor has eight draws per arm. The 20,000 paired bootstrap resamples use original liquid IDs as clusters, retaining all arms, all draws, and both eligible anchors of a liquid. The machine-readable results include separate band and pooled estimates, numbers of affected anchors and parents, and intervals where the sample contains events. For complete loss of organized membership the data give only the observed zero counts.

This post-hoc diagnostic applies the native liquid threshold `melt_absorb_threshold = 3` to the existing launch-ID descendant curves. At each saved time the descendant is the connected organized component with the largest overlap in IDs with the launch nucleus; the native producer defines organized atoms by `w_core + w_pre > 0.50`. Its mass sums the current members’ soft **core** weights. Since retention uses the largest overlap over all components, zero retention means every original atom is outside every organized component at that frame. The scan covers 32 future saved frames from 0.4 through 12.8. Six consecutive frames span 2.0 LJ units from first to sixth. Reentry is allowed. These diagnostics use only existing trajectories and do not enter model acceptance.

[Exact definitions, source SHA-256 fingerprints, counts and intervals](technical/results.json) · [Reproduction program](../../../../../src/training_methods/rate_memory_wm/eval/melt_descendant_dissolution.py)
