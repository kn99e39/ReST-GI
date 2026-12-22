# Current research roadmap

Current owner decision: 2026-12-18. The [architecture](Architecture.md) is authoritative. No historical plan or completed worklog grants implementation permission.

## Current frontier

Develop material-conditioned CoFLO directly in the root package. The active capability targets are composable directional incident and outgoing states, coated and sharp glossy response, nonlocal medium response, heterogeneous composition, point and area lights and frozen-parameter edit evaluation. Preserve existing dielectric behavior. Use original scenes, independent physical references and explicit camera readout of constructed transport state.

## Pose-invariant carrier and relation track

The main geometry track continues independently under the [transform-invariant carrier contract](Architecture.md#transform-invariant-patch-parameterization-owner-contract). Qualify correspondence, joint endpoints, measures, coupling coverage and conservative invalidation. No particular historical carrier or relation algorithm is mandated. Coordinate shared interfaces without replacing the current transport backbone.

## Performance optimization

Runtime optimization stays paused (last paragraph of this document). This section records the current cost structure and the open conditions for the edit-latency target. It authorises no batch.

### Patch-partition persistence and Global-factor reuse after a geometry edit

The owner's stated first step is to bind the patch partition to a surface-intrinsic domain (mesh-local, UV / texture or object-local spatial), so that patch identity, patch relations and the link between patches and Global factors survive a rigid edit. This is the carrier track above, under the [transform-invariant carrier contract](Architecture.md#transform-invariant-patch-parameterization-owner-contract). Binding the partition is a precondition for reuse. It does not by itself make Global factors reusable.

**Where the two execution paths stand.**

| | Canonical CoFLO (root `coflo/`) | Native scalar ECRO on the WL102 mesh carrier |
|---|---|---|
| Patch partition | Object-local already; rectangle, box and sphere only | Object × 6 dominant-normal classes × world-aligned 0.25 m cells (`experiments/ecro_lr3_102/mesh102.py`) |
| Largest cost right after an edit | Sampled coupling passes; the generator is 0.2–1.4 s of a 28–77 s state build ([WL139](worklogs/139_WORKLOG_CANONICAL_COFLO_FRAMEWORK.md), Phase D) | Generator and table: 12.0 ms of a 16.8 ms full recompute at 8,051 patches ([WL133](worklogs/133_WORKLOG_H2_TRANSPORT_ECONOMICS_BASELINE_PROFILING.md)) |

- The world-grid partition is a property of the mesh carrier only. "The generator is the largest post-edit cost" holds for the native path at LR3 scale only.
- Canonical CoFLO is the control case: its patch addresses persist under a rigid edit, and every edit still rebuilds the whole state, generator included.

**What binding the partition secures.**

- Representation persistence: patch identity, area, local frame and stored coefficient addresses stay valid under a rigid edit. On the world-grid carrier a moved object is re-cut and its patch count changes.
- No repartition after an edit. The host-side patch table build of the mesh carrier takes 5.65 s for LR3 (WL133); the cost for one edited object is unmeasured.
- Relations between stationary patches, except where the moved object comes between them. Relations that involve the moved object change physically under any partition.
- The token inputs before message passing (position, normal, area, response features, open fraction) of stationary patches that do not see the moved object.

**What it does not secure: Global-factor reuse.** The generator has the same structure on both paths (`coflo/transport/generator.py`, `experiments/ecro86/model86.py`):

- token inputs are world position, normal and tangent, so the tokens of a moved object change under any partition;
- three rounds of message passing run over the relation matrix F;
- every round adds a global mean over all tokens, so one changed token changes every token.

Under the Architecture rule that a selective update must match the same-architecture full recomputation, the exactly reusable share of the computed factors is therefore zero. The directional heads c and a, 54 % of the native generator time (WL133), have to be re-evaluated for every patch. The one exact incremental form in the current structure is the common latent h = Σ_j Q_j u_j, a sum over patches: replacing the terms of the changed patches is exact only if Q_j of the unchanged patches stays the same, which is the token dependence again.

**What each admissible domain has to provide.** The canonical carrier interface needs: hit → (patch, u, v, local frame); (patch, u, v) → surface point; patch area; and (u, v) uniform in patch area (`coflo/geometry/surfaces.py`, `coflo/transport/field.py`).

- UV / texture space: patches are quads, so the spatial hat lattice applies directly, and a hit is addressed by a table lookup on its UV. UV stretch breaks the area-uniform measure and needs a Jacobian or a changed measure contract. It requires a non-overlapping UV; partial texels at chart borders need their own node masses.
- Mesh-local face clusters: persistence and area sampling are exact. There is no quad (u, v), so each patch needs its own planar parameterization.
- Object-local spatial cells (the WL102 rule with its grid in the object frame): persistence with the existing rule. On curved surfaces the projection departs from area-uniform by up to about 1.7× (bound of the six normal classes).

**Unresolved.**

- Whether the global dependence of the tokens can be bounded or removed at the fidelity the current generator reaches.
- The share of patches one edit actually affects. The LR3 relation matrix has density 1.39 % (WL133); the three-round reach is unmeasured.
- The UV state of the LR3, BMW27 and Spaceship assets (overlap, tiling, missing charts) is unchecked.
- In canonical CoFLO, full generator reuse would remove under 2 % of the post-edit time. Its distance to the 10 / 15 / 20 ms target lies in the sampled coupling passes and the dense response application, which this step does not address.

## Subsequent research objectives (not batch authorisation)

- Establish general scene/material coverage, sharp interreflection and quality-preserving dynamic reuse, including stationary receivers.
- Establish practical scene-scale memory and training feasibility; later qualify quality-matched runtime and edit latency (10 ms optimal, 15 ms preferred, 20 ms acceptable target).
- Evaluate applicable external learned and physical comparators on aligned workloads.
- Extend supported optical domains, non-rigid edits and participating media only under separately approved scope.
- Dataset acquisition and provenance may continue under existing bounded authorisation; expensive reference generation, training and custom datasets require their own scope.

Runtime optimization is paused. Reconstruction research is closed; no mandatory integration. Historical experimental candidates are not active development dependencies. Consult worklogs only when relevant to an actual current problem.
