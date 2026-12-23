# Current research roadmap

Current owner decision: 2026-12-18. The [architecture](Architecture.md) is authoritative. No historical plan or completed worklog grants implementation permission.

## Current frontier

Develop material-conditioned CoFLO directly in the root package. The active capability targets are composable directional incident and outgoing states, coated and sharp glossy response, nonlocal medium response, heterogeneous composition, point and area lights and frozen-parameter edit evaluation. Preserve existing dielectric behavior. Use original scenes, independent physical references and explicit camera readout of constructed transport state.

## Pose-invariant carrier, relation and Global-factor reuse track

Active owner direction (2026-12-23). Develop the current canonical `coflo/` package under the [transform-invariant carrier contract](Architecture.md#transform-invariant-patch-parameterization-owner-contract), independently of the concurrent runtime/scene-scale work. The track has the following ordered decision gates; this roadmap does not authorize later experiments automatically.

1. **Persistent local patch partition.** Qualify a pose-independent carrier for current primitives and general mesh surfaces, including stable semantic patch identity, support, spatial and angular coordinates, forward/inverse endpoint mapping, local frames, areas and integration measures. The existing primitive carrier is already object-local; preserve its qualified behavior. Evaluate partitions that avoid or mitigate the sphere-pole concentration artifact and preserve continuity at artificial chart boundaries without smoothing genuine physical creases or material/side discontinuities. Mesh-local, UV/texture, object-local spatial and other valid domains are admissible; adaptive resolution and following mesh seams/edges are not requirements. A new carrier must not silently change the meaning of existing learned/coefficient state. Distinguish pose persistence from reparameterization or checkpoint migration.
2. **Relation validity and selective state update.** With a qualified carrier, identify exactly which source, coupling, response and state dependencies change under rigid edits, including stationary receivers with altered visibility. Qualify joint endpoint records and conservative invalidation, comparing same-architecture full and selective rebuilds at the edited state. Separate semantic addresses from storage and record versions; preserve physical measures, path ownership and stochastic estimator semantics. Stable partition alone does not make a relation or transport value reusable.
3. **Global-factor reuse.** Audit the actual canonical Global generator's geometry and material dependencies. Its current token path includes world position/frame, open fraction, relation-weighted message passing and a global mean at each round; directional heads also consume world bin directions. Therefore no nontrivial factor-reuse share under a general edit is guaranteed by carrier persistence. Distinguish frozen learned weights, source-independent computed factors, source-dependent sender latent and aggregate, and incident/outgoing field values. Characterize exact invalidation and recomputation first; then evaluate a bounded generator-dependency redesign only under a separately approved experiment, preserving Global transport fidelity and current physical semantics. An incremental sum of sender contributions is valid only when every changed term is accounted for, including factor changes. Approximate reuse needs a separate measured error contract, not implicit stale state.
4. **End-to-end reuse validation.** Establish actual avoided work, quality-matched full-versus-selective equivalence, fidelity against independent physical reference and complete edit-to-valid-GI cost. Report per-component reuse shares, memory and initialization costs and physically affected stationary regions. Do not equate frozen parameters or camera-only state reuse with selective transport update. Scene-scale feasibility remains a distinct qualification.

Shared-interface work must preserve the current learned response, optical and medium contracts. The assembled readout currently joins conforming nodes within a carrier face; extension to mesh charts requires matching physical endpoints and directions and correct measures. Chart seams are not automatically physical discontinuities. Unknown validity is conservative invalidation. Historical carrier/relation implementations are evidence and potential technical references, not mandatory dependencies.

Runtime optimization remains separately scoped. The current canonical state build has large sampled coupling and response costs; Global-factor reuse is an architectural objective, not by itself a claim that the frame-time target is reachable. Do not import timing or reuse claims from historical native paths.

## Subsequent research objectives (not batch authorisation)

- Establish general scene/material coverage, sharp interreflection and quality-preserving dynamic reuse, including stationary receivers.
- Establish practical scene-scale memory and training feasibility; later qualify quality-matched runtime and edit latency (10 ms optimal, 15 ms preferred, 20 ms acceptable target).
- Evaluate applicable external learned and physical comparators on aligned workloads.
- Extend supported optical domains, non-rigid edits and participating media only under separately approved scope.
- Dataset acquisition and provenance may continue under existing bounded authorisation; expensive reference generation, training and custom datasets require their own scope.

Runtime optimization is paused. Reconstruction research is closed; no mandatory integration. Historical experimental candidates are not active development dependencies. Consult worklogs only when relevant to an actual current problem.
