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
