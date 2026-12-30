# Baseline roles and evidence strategy

This document defines evaluation roles, not implementation dependencies. [Architecture](Architecture.md) owns the current CoFLO baseline.

## Mandatory baseline terminology and comparison gate

- Physical reference: independent qualified path tracing or analytic reference, with declared material semantics, path support, sampling uncertainty and radiometric conventions.
- Neural Full Recompute: rebuild/retrain/refit an external method's invalidated learned representation at the edited state using its native lifecycle. Include data generation, optimization, export/loading and inference. Never substitute a path-traced rerender.
- Native Reuse: evaluate an external method's valid native reuse without forcing artificial retraining.
- Same-architecture F/S: compare full transport-state rebuild and selective update with identical learned parameters and physical inputs. This is not neural retraining.
- Stale state: negative control for edit response. Oracle controls isolate representation capacity, coupling and avoided work; they are not learned-method evidence.

External comparators (including 8DNA, TransGI and other applicable learned GI methods) are evaluation subjects, not CoFLO dependencies. Qualify implementation, workload, native lifecycle and physical reference before comparison. Do not claim superiority without aligned quality and complete costs.

## Evidence contract

Freeze primary metrics, support, controls and interpretation before confirmatory evidence. Preserve historical protocols and results. Distinguish synthetic semantics, actual learned behavior, rendered scene fidelity and architecture viability. Use independent reference replicas when noise affects conclusions. Match path families and estimands; report exclusions and confounds.

Measure linear HDR, energy, spatial/directional fidelity and recognizable reflected structure; do not hide artifacts with exposure or reconstruction. For dynamic tests compare updated, stale and edited physical reference with frozen parameter identity. Report actual state reuse separately.

Account for source, geometry, coupling, response, solve, readout, memory, initialization and relevant training/rebuild costs. Report edit-to-valid-GI and sustained frame time separately. Preserve dataset provenance, licenses, original external sequences and split identities. Negative and inconclusive outcomes remain valid evidence; no automatic successor or adoption.

## Surface partition

Where the partition cuts a surface follows from rules with hand-chosen constants, and the patch size is chosen for every scene. No optimality and no error bound is claimed for it. The area and the measure on a patch are exact for any cut, and the partition depends on the shape and the UV of an object alone.

- The method may be justified by published work: division once for each object, without the light, by normal and size, with heuristics.
- The constants may not. A claim that images depend little on them, or that the error falls as the patches shrink, needs measurements in our own renderer: the patch size and the angle of curvature at least, one factor at a time, against path tracing, also with objects and lights turned, with the partition of every setting shown.
- Such an ablation is kept apart from the training by the explicit composition as a control; a few settings are then checked with trained generators. What counts as insensitive is frozen before the first confirmatory run.
- Constants that differ between scenes are reported as such.

Not established at present: the sensitivity of the images to these constants on the atlas partition. Prior work, the argument and the draft of the ablation: [plan](plans/PATCH_PARTITION_PRIOR_WORK_AND_ABLATION.md).
