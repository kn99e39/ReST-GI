# WL141 — Persistent Local-space Functional Carrier for Canonical CoFLO

Append-only record. Verdicts are frozen where marked; the agent's own reading is labelled apart from them.

## 0. Start record

- Started 2026-12-23 15:45 (local) on the owner's brief (section 1, verbatim). Number 141 confirmed by the owner
  2026-12-23 (it was unused in docs/worklogs, evaluation and experiments).
- Track: first gate of docs/RESEARCH_ROADMAP.md "Pose-invariant carrier, relation and Global-factor reuse track"
  (persistent local patch partition). This batch addresses the carrier contract only.
- Base revision: ecro_lr3_adapter 7b46deef47476dc5c24d019df1968bfeb2b76919. It contains the WL139D adoption
  (merge 92f4b2df: v2 atom medium with address-product accumulation, assembled readout), the glass Playground
  (b17a3765) and the atom medium cache release (fd0b6d7c).
- Isolation: worktree C:/Projects/ReST-GI_wt141, branch `coflo141-carrier`. The main working tree holds the
  uncommitted edits of the WL140 session and is not edited by this batch.
- Machine: local PC, RTX 5080 16 GB, Windows 11. Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6,
  numpy 1.26.4 (venv external/8dna26/.venv-cu128 of the main tree). No server is used unless the owner names one.
- Owner order 2026-12-23 (after the brief): first receive the triangle-mesh implementation of the WL140 session
  ("Canonical CoFLO 성능 최적화"; coflo/geometry/mesh.py and related files, uncommitted in the main tree) and put it
  in this batch's scope. The handoff request was sent to that session at 15:50; section 2 records the outcome.
- Code of the batch: experiments/coflo141/. Reviewer artifacts: evaluation/141/. Raw output: results/coflo141/
  (gitignored).

## 1. Brief (frozen text)

```text
DIRECTION

WL141 (provisional) — Persistent Local-space Functional Carrier
for Canonical CoFLO

Begin the Local Patch Partitioning and Global-factor Reusability
research track from the current canonical CoFLO implementation.

This batch addresses the carrier contract only. It establishes
the persistent functional domain required by subsequent selective
relation updates and Global-factor reuse.


PURPOSE

A geometry edit must not invalidate the semantic meaning of
stored functional coefficients merely because a surface has
changed its world-space position or orientation.

The current canonical primitive carrier already provides
object-local addressing for rectangles, boxes and spheres.

However:

- General triangle meshes are not supported by that carrier.
- The sphere partition has convergent spatial poles.
- General chart-boundary correspondence remains unqualified.
- The adopted assembled readout assumes compatible nodes
  within a carrier face.
- General mesh parameterizations must preserve the physical
  integration measures consumed by CoFLO.

Establish a generalizable local carrier without sacrificing
the demonstrated transport fidelity of canonical CoFLO.


CENTRAL INTENT

Can a persistent, surface-intrinsic partition provide
pose-independent functional coefficient domains on general meshes,
while preserving physical transport semantics and controlling
partition-induced artifacts?

A local partition is a prerequisite for Global-factor reuse,
not proof that Global factors or transport values are reusable.

Do not interpret "adaptive patch fitting" as adaptive resolution.

The primary hypothesis concerns the ownership and
parameterization of the functional domain.


1. CURRENT STATE & SOURCES

Read:

- AGENTS.md
- docs/Architecture.md
- docs/RESEARCH_CENTRIC_TOPIC.md
- docs/RESEARCH_ROADMAP.md
- docs/BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md
- WL139 canonical framework
- WL139D adopted medium and assembled readout
- Relevant WL129–131 carrier and correspondence findings

Inspect the current production interfaces in:

- coflo/geometry/surfaces.py
- coflo/transport/field.py
- coflo/transport/lattice.py
- coflo/transport/readout.py
- coflo/transport/coupling.py
- coflo/transport/compose.py
- coflo/transport/scene_state.py
- Relevant geometry and renderer adapters

Inspect generator.py only to understand carrier consumers
and compatibility requirements.

The canonical framework includes WL139D C1 A:

- v2 atom medium with address-product accumulation;
- assembled conforming lumped readout.

At owner review, the corresponding merge on ecro_lr3_adapter
was 92f4b2df9c232a5d5804e0c01669707ed31fbe6c.

Verify the current revision before starting.

The concurrent WL140 session is working on canonical CoFLO.
Coordinate the shared interfaces and use an isolated branch
or worktree.

Do not overwrite its uncommitted work or assume permission
to merge overlapping changes.

Confirm the proposed WL141 number is available. Resolve any
collision with the owner before freezing the numbered batch.

WL129–131 are historical evidence, not adopted implementation
dependencies. In particular, preserve B1-QP's ownership and
lifecycle findings without automatically reusing its code
or rejected relation-discovery candidates.


2. SCOPE & INVARIANTS

Preserve:

- The current canonical CoFLO backbone.
- Incident and outgoing functional-state semantics.
- Learned intrinsic response and medium/optical ownership.
- Source, coupling, response and Global transport decomposition.
- Current directional and spatial representation capacity.
- Physical integration measures and radiometric normalization.
- Existing qualified primitive-carrier behavior.
- Historical checkpoints, results and negative evidence.

Change ONLY:

- Spatial carrier construction and parameterization.
- Semantic patch identity and endpoint addressing.
- Required geometric chart and measure handling.
- Carrier-dependent readout correspondence.
- Minimal adapters needed to consume the new carrier in CoFLO.

Do NOT tune:

- Neural network capacity.
- Global Generator architecture.
- Training objectives.
- Material properties.
- Angular resolution.
- Coupling sample budgets to conceal carrier defects.
- Patch count or spatial resolution as a substitute for
  addressing the primary research question.


3. TASK & AGENT DISCRETION

A. Audit the current carrier contract.

Identify all assumptions made by its consumers.

In particular, verify:

- World hit to patch and local coordinates.
- Patch and local coordinates to a physical surface point.
- Primitive, material, side and medium ownership.
- Local frame and directional-coordinate construction.
- Patch area and node integration masses.
- Surface sampling and inverse mapping.
- Shared-node correspondence used by assembled readout.
- Carrier identity, pose revision and state compatibility.

Explicitly distinguish semantic identity from storage index.

Identify any consumer that assumes a rectangular face grid,
equal patch areas, a particular primitive kind, or
area-uniform chart coordinates.


B. Select and implement a generalizable local partition.

The permissible domains include:

- Mesh-local coordinates.
- UV or texture space.
- Object-local spatial coordinates.
- Other surface-intrinsic parameterizations.

Patches are not required to follow existing triangle edges,
mesh seams, connectivity boundaries or authoring groups.

Hierarchical partitioning is allowed if justified, but neither
hierarchy nor adaptive resolution is the research objective.

Select a bounded mechanism and justify it before primary
evaluation. Do not implement a large unrelated candidate sweep.

The mechanism must support an actual triangle mesh, not just
better parameterization of analytic primitives.

Handle relevant cases such as:

- UV overlap, tiling and missing UV data.
- Curved and disconnected surfaces.
- Coincident or nearby geometry.
- Chart boundaries and singularities.
- Geometric versus shading normals.
- Material boundaries and genuine physical creases.
- Deterministic boundary ownership.

Where needed, use primitive identity and barycentric
coordinates instead of ambiguous world-position recovery.

Never silently assign a hit to an unrelated nearby surface.


C. Preserve the functional measure.

Current functional states use flux moments over coordinates
whose spatial measure is uniform in patch area and whose
directional measure is projected solid angle.

A new parameterization is acceptable only if:

1. It preserves the existing measure contract; or
2. Its area Jacobians, node masses, sampling and readout
   are made mutually consistent.

Do not assume uniform UV samples correspond to uniform
surface-area samples.

Verify conservation and normalization for both encoding
and decoding, including irregular chart boundaries.

A coordinate change that fixes addressing but introduces
radiometric bias is not a valid carrier.


D. Establish rigid-transform invariance.

For the same material point:

    x' = R x + t

qualify:

    psi_G'(x') = psi_G(x)

The same semantic patch must retain its support, local
spatial coordinates and basis meaning.

Directional frames must co-transform under R.

Evaluate translation, rotation, combined edits, consecutive
edits and return to the original pose.

Track coefficient-domain identity independently of actual
radiance or transport-value validity.

Do not require radiance values to remain unchanged when
external illumination or coupling changes.

Use deterministic or explicitly qualified boundary rules.

Repartitioning at every rigid edit is forbidden.


E. Qualify chart boundaries and pole artifacts.

WL139D adopted assembled lumped readout and substantially
reduced artifacts, but spatial sphere poles remain unresolved.

Investigate whether the selected general partition can
avoid or materially reduce concentrations of degenerate
patches and frame discontinuities.

The solution must not be a sphere-specific artifact mask,
special-case renderer or arbitrary smoothing filter.

At artificial chart boundaries, identify which nodes
represent the same physical point and physical direction.

Only assemble physically compatible degrees of freedom.

Where local frames differ, account for directional
correspondence rather than averaging incompatible node indices.

Preserve actual discontinuities at material boundaries,
physical creases or distinct medium/side domains.

Measure whether the artifact is reduced, displaced to a
different chart boundary, or replaced by another error.


F. Validate inside canonical CoFLO.

Implement the selected carrier as a reusable canonical-package
mechanism in the isolated candidate revision.

Do not make coflo/ depend on experiments/.

Run the actual CoFLO field, coupling and readout interfaces.

First qualify geometry, measure and transport contracts with
physical and analytic controls.

Then exercise the current learned transport components wherever
the existing checkpoints and coefficient domains are compatible.

If changing the partition renders a checkpoint or medium kernel
incompatible, identify that incompatibility explicitly.

Do not silently reuse incompatible weights or state, reinterpret
coefficient addresses, or introduce a lossy compatibility adapter.

Do not launch a new full training campaign to overcome this
incompatibility. Report whether a separately authorized
qualification would be needed.


4. EXPERIMENT & CONTROLS

Freeze the primary protocol before confirmatory evaluation.

A. Synthetic contract fixtures

Include:

- Planar surface.
- Smooth curved surface.
- Multiple adjacent charts.
- Genuine crease or material discontinuity.
- Closely spaced or coincident surface ownership.
- Rigid edits and repeated pose restoration.

Use analytic fields with known spatial and directional
variation to establish measure conservation, address
invariance and reconstruction accuracy.


B. Canonical regression and artifact fixture

Use the existing primitive carrier as the unchanged baseline.

Include the adopted WL139D readout and relevant sphere/SSS
artifact witness.

Use a known smooth field to isolate carrier-induced artifacts
from learned medium response and Monte Carlo noise.

If an analytic surface is tessellated, distinguish geometry
approximation error from the carrier effect. Matched A/B
comparisons must use the same physical geometry.


C. Real mesh qualification

Use at least one actual nontrivial mesh from the existing
research assets, such as an LR3 or BMW27 object.

Check the real asset's chart quality, coverage, ownership,
area, local frames and pose-invariant correspondence.

Where feasible, place a real mesh in a qualified canonical
transport fixture and assess its transport and readout
against an independent physical reference.

A whole-scene LR3 or BMW27 training run is not required.

If full production execution is infeasible, distinguish
mesh-scale geometry evidence from transport integration evidence.


D. Controls

Keep representation capacity and sampling conditions matched
where possible.

For comparable partitions, match the effective patch budget
and report the actual spatial support and node count.

If an exact matched budget is impossible, declare the
difference prospectively and account for it.

Do not claim artifact improvement from using substantially
more coefficients.

Use independent sampling replicas where stochastic
uncertainty affects interpretation.


5. EVIDENCE & EVALUATION

Report:

Carrier correctness:

- Surface coverage.
- Correct primitive/material/side ownership.
- Address and surface-point round-trip error.
- Local-frame and direction consistency.
- Area and integration-measure error.
- Degenerate, overlapping or ambiguous chart regions.

Persistence:

- Semantic patch identity retention.
- Patch support and coefficient-domain correspondence.
- Spatial and directional coordinate consistency.
- Unnecessary repartitioning or reprojection.
- Repeated-edit and return-to-pose behavior.

Fidelity:

- Flux conservation.
- Analytic-field approximation error.
- Patch/Chart edge discontinuity.
- Pole-region error and artifact magnitude.
- Physical crease preservation.
- Linear HDR and relevant HIGH/state-space error
  in applicable transport fixtures.

Economics:

- Initial partition construction time.
- Pose-update time.
- Patch count and node count.
- Carrier metadata memory.
- Addressing and readout overhead.

Produce reviewer-facing figures:

- Partition visualization on the actual mesh.
- Before/after rigid-edit correspondence.
- Local coordinate and frame visualization.
- Sphere pole and chart-boundary close-ups.
- Reference, baseline and candidate transport comparisons.

Declare numerical tolerances, statistical precision
requirements and non-inferiority criteria before
confirmatory runs.

Preserve the distinction between synthetic correctness,
real-mesh correctness and learned transport qualification.


6. STOP CONDITIONS & DO NOT

Stop or narrow the verdict if:

- The same surface point cannot retain its semantic address.
- Surface ownership is ambiguous or incorrect.
- Sampling and decoding use inconsistent physical measures.
- Fidelity requires substantially increased representation size.
- A chart change silently invalidates learned state.
- Existing canonical contracts cannot be preserved.
- Qualified integration is blocked by concurrent changes.

Do NOT:

- Rebuild around model86 or historical native ECRO.
- Reintroduce a historical scalar carrier by default.
- Force patches to follow mesh edges or UV seams.
- Substitute adaptive resolution for local parameterization.
- Add shape-specific transport shortcuts.
- Redesign Global Generator dependencies.
- Implement speculative Global-factor reuse.
- Introduce selective caching without dependency validation.
- Replace learned transport with explicit physical GI.
- Start a successor batch or merge into the main branch
  without owner authorization.


7. TESTING & REPRODUCIBILITY

Run focused tests for:

- Carrier construction and deterministic addressing.
- Area and coordinate measure correctness.
- Rigid transformation invariance.
- Primitive and side ownership.
- Chart-boundary correspondence.
- Functional field encode/decode/sample contracts.
- Conservation and readout.
- Existing canonical primitive-carrier regression.

Run relevant package regression before proposing adoption.

Freeze and commit implementation and primary protocol before
confirmatory evidence runs.

Record:

- Exact baseline and candidate commit hashes.
- Environment and seeds.
- Mesh and chart provenance.
- Parameterization configuration.
- Checkpoint identities and compatibility.
- Protocol and artifact hashes.

Do not require unrelated historical experimental regressions.


8. WORKLOG & LIVING DOCUMENTS

Create an append-only WL141 worklog and matching evaluation
directory, subject to confirmed numbering.

Record the selected partition mechanism, the alternatives
considered, invariants, limitations, evidence and verdicts.

Keep historical WL129–131 and WL139D results unchanged.

The active staged reuse track is documented in
docs/RESEARCH_ROADMAP.md.

Do not append experiment history to central living documents.

Update current implementation contracts only if the owner
adopts the candidate. Do not replace canonical behavior
prematurely.


9. FINAL REPORT

Separate:

Implementation Fact
Measurement
Observation
Interpretation
Unresolved Question
Architecture Verdict
Reproducibility

Provide separate verdicts for:

- Pose-independent semantic carrier.
- General mesh ownership and parameterization.
- Physical measure correctness.
- Chart/pole artifact mitigation.
- Canonical transport compatibility.
- Preservation of the current representation budget.

Do not claim Global-factor reuse from successful
patch-address persistence alone.

Identify what remains necessary before the next
relation-invalidation and Global-factor experiment.

No independent successor implementation is authorized.


COMPLETION CONDITION

This batch is complete when we can answer:

"Does canonical CoFLO have a qualified local functional
carrier that preserves semantic coefficient domains under
rigid mesh transformations, without compromising physical
transport semantics or demonstrated fidelity?"

The result must establish whether the candidate is a viable
foundation for subsequent selective relation reconstruction
and Global-factor reuse.

A negative or conditional finding is valid.

Preserve unresolved issues and distinguish missing evidence
from a demonstrated failure.
```

## 2. Hand-over of the WL140 triangle-mesh carrier (owner order, 2026-12-23)

- Owner decisions:
  - the triangle-mesh carrier built in the WL140 session moves into this batch's scope; WL140 keeps layout, state and
    scale (confirmed by the owner in both sessions, about 16:00);
  - the batch's branch is named `Canonical_CoFLO` and is the main working branch from here on (the worktree branch
    was renamed from `coflo141-carrier`; base 7b46deef).
- Source: the uncommitted main-tree working files of the WL140 session over 7b46deef. The WL140 session's note and
  hash list are copied to experiments/coflo141/handoff/ (HANDOFF.md, sha256.txt). All 21 listed files matched their
  sha256 when copied (2026-12-23 15:58).
- Taken, byte-identical (group A, carrier and scene interface): coflo/geometry/mesh.py, coflo/geometry/surfaces.py,
  coflo/physical/mesh_scene.py, coflo/physical/tracing.py, coflo/physical/response_sampling.py,
  coflo/rendering/film.py, coflo/rendering/transport_camera.py, coflo/scene.py, coflo/transport/relations.py,
  tests/test_coflo_mesh_carrier.py.
- Taken as lines only (group M, files that also hold WL140's scalable-state code):
  - coflo/transport/coupling.py: `encode(..., prim=None)` and `encode_incidence` passing `inc.prim`;
  - coflo/training/targets.py: `prim` passed to `encode`;
  - coflo/transport/generator.py: `PatchGeometry` calls `locate(..., patch=patch)`.
- Not taken (group B, WL140's scope): coflo/transport/layout.py, field.py, compose.py, operator.py, scene_state.py,
  coflo/training/global_training.py, tests/test_coflo_layout.py, `divide_field`, `couple_stream`, and the WL140 guard
  in readout.py. States in this batch are on the dense lattice of the committed package.
- Check after the import (local 5080): tests mesh carrier, surfaces, readout, scene state, package, transport B1 / B2,
  optical room: 37 passed, 2 skipped.
- Consequences recorded by the WL140 session: its results stay evidence for the snapshot bytes only; it does not edit
  the carrier files from here and sends requests instead.

## 3. Audit of the carrier contract (brief 3A), base 9ceb8c8c

Read from the code; numbers in section 4 and later.

### 3.1 What the carrier provides and who uses it

| Contract item | Primitive faces (rect, box, sphere) | Mesh faces (imported WL140 carrier) |
|---|---|---|
| World hit → patch and local coordinates | `locate(surface, p)`: the surface index comes from the ray hit's shape; a box face is the nearest face plane; (u, v) from the face formula, floor to the patch grid | `locate(surface, p, w, prim, patch)`: the triangle index gives the dominant-normal class, the point gives the grid cell; without `prim` all six classes of the cell compete and the nearest piece wins |
| Patch and local coordinates → surface point | `rays(patch, bin, q)`: closed form | `MeshChart.points`: inverse sweep over the pieces of the patch (Newton iteration) |
| Ownership | surface = scene shape (spec); a two-sided rectangle has a second face for the back | surface = scene shape; side by the sign of the direction against the shading normal; back-side patches only where the spec is two-sided |
| Local frame | rect: edge u and the face normal; sphere: azimuthal tangent and the radial normal (tangent undefined at the two poles, fallback (1, 0, 0)) | normal = interpolated vertex normal (face normal without vertex normals); tangent = chart axis a projected off the normal; it changes with the class |
| Area and node masses | equal patch areas within a face; (u, v) uniform in area; node masses = hat volumes | patch area = clipped triangle area; (u, v) uniform in area by the sweep map; node masses = hat volumes |
| Sampling and inverse | `field.sample / draw` then `rays`; inverse `address` | same interface |
| Shared nodes used by the assembled readout | neighbours of one face grid (u wraps on the sphere); never across faces; pole edges not joined | none: a mesh face is registered as `nu = NP, nv = 1`, which is not a grid |
| Carrier identity, pose revision, state compatibility | `scene_state.carrier_hash` = shape ids, kinds and poses: it changes under every rigid edit | same hash; the mesh partition (vertices, patch size) is not part of it |

Consumers (grep over coflo/ and coflo_playground/):
- Only `coflo/transport/readout.py` reads carrier internals (`_faces`, `face_base`, the face kind).
- Every other consumer uses `NP`, `NB`, `patch_area`, `patch_surface`, `bin_projected`, `locate`, `address`, `rays`,
  `set_pose`, `specs`, `index`: field.py, coupling.py, compose.py, operator.py, generator.py, relations.py, medium.py,
  domain.py, scene_state.py, transport_camera.py, response_sampling.py, global_training.py, medium_training.py.

### 3.2 Assumptions found

- **Semantic identity = storage index.** A patch is known only by its row number: `face_base[f] + iu + nu * iv` on a
  primitive, the rank of the sorted (class, cell) key on a mesh. Nothing records the semantic key apart from the
  storage order, and states carry no carrier identity besides their length.
- **No pose-independent carrier identity.** `carrier_hash` mixes partition and pose, so a state cannot tell "same
  coefficient domain, new pose" from "another carrier". The mesh data and the patch size are not hashed at all.
- **Area-uniform chart coordinates** are assumed by: `FunctionalField.radiance` and `AddressField.radiance` (density
  divided by patch area), `AddressField.sample` and `relations.form_factors` (uniform `q` = uniform in area),
  `readout.assemble_values` (equal node measures on both sides of an edge, equal patch areas within a face).
  Measure-free (flux moments only): `field.add`, `FunctionalField.sample / draw`, `SpatialWeights`, coupling.
- **Rectangular face grid** is assumed only by `readout.assemble_values` (neighbour = next index in a `nu x nv` grid).
- **Primitive kind** is assumed by `readout.assemble_values` (u wrap for kind `sphere`) and by `carrier_hash`.
- **Equal patch areas** are assumed by `readout.assemble_values` (plain average of the two edge moments).
- **Patch centre at q = 0.5** (generator features, medium address features) and patch-level form factors assume one
  connected patch; a mesh patch that holds several layers has no single centre.

## 4. Mechanism selection (brief 3B), recorded before the primary evaluation

### 4.1 Development measurement behind the choice (no result of the batch)

`experiments/coflo141/repr141.py` projects a known smooth radiance field f(x, w) (object frame) onto the outgoing
lattice (5 x 5 spatial, 11 x 11 angular nodes per address) by deterministic quadrature and reads it back; no transport
and no Monte Carlo noise. Sphere of radius 0.5; the mesh is an icosphere with 5,120 triangles and exact vertex normals.
`dev_sphere.py`, local 5080, 2026-12-23 16:40. Relative errors; "edge step" is the jump of the read radiance across a
patch edge with the truth jump removed; "pole cap" and "corner cap" are 12 degree caps around the two lat-long poles
and around the eight cube-corner directions.

| Carrier | Patches | Readout | RMS | max | pole cap RMS | corner cap RMS | edge step RMS / p99 | collapsed edge samples |
|---|---|---|---|---|---|---|---|---|
| primitive sphere 12 x 6 | 72 | lumped | 1.08 % | 23 % | 5.75 % | 1.36 % | 4.29 % / 10.3 % | 576 of 6,912 |
| primitive sphere 12 x 6 | 72 | assembled (adopted) | 0.78 % | 23 % | 5.74 % | 0.71 % | 0.01 % / 0.01 % | 576 |
| mesh, WL140 chart, size 1/3 | 54 | lumped (= assembled: no spatial pass on a mesh) | 0.67 % | 13 % | 0.30 % | 0.70 % | 2.88 % / 7.65 % | 802 of 5,184 |
| mesh, WL140 chart, size 0.25 | 96 | lumped | 0.58 % | 19 % | 0.73 % | 1.14 % | 2.17 % / 5.70 % | 1,152 of 9,216 |
| mesh, WL140 chart, size 0.5 | 24 | lumped | 1.08 % | 28 % | 1.10 % | 1.74 % | 4.67 % / 15.7 % | 576 of 2,304 |

- The harness reproduces the WL139D pole witness: the lat-long sphere keeps 5.7 % RMS in the pole caps under both
  readouts, while the assembled readout removes the steps on its regular edges.
- The mesh partition has no pole concentration (0.3 % in the same caps with fewer patches), but its patch edges step
  by 2 to 3 % RMS and nothing assembles them. 12 to 25 % of its chart edges are collapsed (an edge of the unit square
  maps to one point).

### 4.2 Alternatives considered

| Candidate | Reading | Decision |
|---|---|---|
| UV / texture-space quad grid | Needs non-overlapping, complete UVs; area non-uniform; seams need an edge map. The real assets have overlap, tiling and missing charts; a fallback partition would still be needed. | Not selected |
| Triangle clusters with per-patch planar charts | Exact persistence and area sampling; no common quad chart, no correspondence between patches without more structure. | Not selected |
| Equal-area cube map of the sphere | Removes the poles of the sphere only; it is a parameterisation of one analytic primitive and says nothing about meshes. | Not selected (brief 3B, 3E) |
| Object-local cell partition, WL140 chart as imported (measure-preserving sweep map) | Works on any triangle mesh; uniform measure, so no consumer changes; no poles. Defects by construction and in 4.1: the area-fraction coordinate has a square-root singularity wherever a patch narrows to a point along the sweep axis (the same kind of singularity as the lat-long pole); along the second axis the nodes of neighbours do not coincide on curved surfaces; no assembled readout. | Baseline arm of the mesh comparison |
| **Object-local cell partition with a regular sweep chart and node-correspondence assembly** | Same partition, identity and budget as the imported carrier. u is linear in the sweep axis a (no singularity; a patch that narrows to a point has a vanishing area weight there, as polar coordinates do); v stays the conditional area fraction on the section. The area measure is then A_p w_p(u) du dv with a per-patch weight w_p, so node masses, radiance evaluation, area-uniform sampling and the assembled readout take w_p (brief 3C, option 2). Nodes of two patches are one degree of freedom when they are the same surface point with the same local frame on the same surface and side; that rule is geometric, so it needs no grid and keeps creases, sides and materials apart. | **Selected** |

Reasons for the selection:
- It is the smallest change that addresses both measured defects of the imported mesh carrier (singular chart ends,
  unassembled edges) without touching the partition, the patch count or any learned component.
- The partition is the one the owner put in scope; primitives keep their code path and their states.
- Non-uniform measure is confined to one axis and one per-patch table; flux-moment operations stay measure-free.

Bounded scope of the mechanism (declared now):
- `MeshChart(chart="area" | "linear")`; the default stays `"area"` (the imported behaviour, WL140's snapshot bytes).
- Carrier: per-patch u node masses, chart density, area-uniform draws, and an identity that separates partition
  from pose.
- Field / relations: radiance with node masses; area-uniform draws where a consumer assumes them.
- Readout: node-correspondence assembly for mesh faces; the primitive path stays as adopted.
- Not in this mechanism: merging sliver patches, splitting layers by connectivity, a frame field that is continuous
  across normal classes, any change of the angular lattice. Each is reported where it limits a result.

### 4.3 Development after the selection (no result of the batch), 2026-12-23 evening

Same harness as 4.1 (`dev_sphere.py`, `dev_edges.py`; icosphere with 5,120 triangles unless stated). Readouts: L
lumped, A assembled, R assembled with the edge reconstruction of 4.4. "linear" is the regular sweep chart of 4.2.

Findings, in the order they were made:

1. **The linear chart alone changes nothing under the lumped readout** (size 1/3: RMS 0.67 %, edge step 2.82 % /
   7.03 %, against 0.67 %, 2.88 % / 7.65 % for the imported chart). The steps come from the one-sided edge nodes,
   not from the square-root ends of the area chart.
2. **Node-correspondence assembly removes the step exactly where nodes correspond and nowhere else.** By edge
   category (linear chart, size 1/3, edge step RMS under L -> A): edges whose nodes are all joined 2.76 % -> 0.01 %;
   edges with some joined nodes 2.72 % -> 2.55 %; edges between normal classes 3.07 % -> 3.21 %. The linear chart
   joins about twice as many nodes as the imported chart (432 against 228 members at size 1/3).
3. **Joining the nodes of a collapsed chart edge with each other is wrong.** The five nodes of a patch on an edge that
   maps to one point are the limits along five directions of a fan; summing them raised the maximum error of a
   patch from 13 % to 21.5 %. A patch with several nodes at one point is therefore not a member of that group.
4. **The remaining steps are a centroid bias, not noise.** A lumped node value estimates the field at the centroid
   of its hat. On an edge without a corresponding node on the other side that centroid lies a third of a lattice
   step inside, on both sides independently. Extrapolating the node value linearly from the centroids to the node
   (4.4) brings partly joined edges from 2.55 % to 0.59 %.
5. **Edges between normal classes stay at 1.5 to 2.4 % even then**, for three separable reasons:
   tessellation (the class of a triangle follows mesh edges, so the boundary is a zigzag: 2.40 %, 2.17 %, 1.57 %,
   1.50 % at 1,280, 5,120, 20,480 and 81,920 triangles); the sweep chart meets the boundary in a collapsed point,
   where the chart has a square-root kink; and the local frames differ across the boundary, so those nodes are
   never one degree of freedom.
6. **A per-patch sweep axis removes the collapsed points on class boundaries except in the cells where three
   classes meet.** With the sweep axis chosen as the in-plane axis towards which the patch tilts least, both sides
   of a class boundary sweep along the axis they share, and the boundary becomes a chart edge of constant v.
   Collapsed edge samples fall from 864 to 576 (size 1/3) and from 1,152 to 576 (size 0.25); class-boundary
   steps without a collapsed edge are 0.30 to 0.40 % under R. The price: neighbours of one class with different
   sweep axes no longer have corresponding nodes on curved surfaces (v is the conditional area fraction, not
   linear), 0.9 to 1.1 % under A and 0.2 % under R.
7. **A defect of the imported carrier.** A chart line x_a = a that passes exactly through shared vertices or edges
   of the clipped pieces counted both sides, so `points` mapped v along a doubled section there. The area chart
   rarely lands on such a line; the lattice nodes of a linear chart on a regular mesh always do. Found by the
   linear-field test (a flat sheet read 3.7 % wrong on its node lines); fixed in `_section` (half-open ranges).

| Carrier (sphere, 5,120 triangles) | Patches | Readout | RMS | max | pole cap RMS | corner cap RMS | edge step RMS / p99 |
|---|---|---|---|---|---|---|---|
| primitive 12 x 6 | 72 | A (adopted) | 0.78 % | 23.4 % | 5.74 % | 0.71 % | 0.01 % / 0.01 % |
| mesh, imported chart, 1/3 | 54 | L | 0.67 % | 13.1 % | 0.30 % | 0.70 % | 2.88 % / 7.65 % |
| mesh, imported chart, 1/3 | 54 | A | 0.61 % | 13.1 % | 0.29 % | 0.70 % | 2.53 % / 7.93 % |
| mesh, linear, class sweep, 1/3 | 54 | A | 0.54 % | 12.8 % | 0.30 % | 0.64 % | 1.96 % / 6.94 % |
| mesh, linear, class sweep, 1/3 | 54 | R | 0.38 % | 15.8 % | 0.30 % | 0.38 % | 1.05 % / 5.29 % |
| mesh, linear, tilt sweep, object frame, 1/3 | 54 | A | 0.52 % | 10.1 % | 0.30 % | 0.64 % | 1.95 % / 6.18 % |
| **mesh, linear, tilt sweep, object frame, 1/3** | 54 | **R** | 0.36 % | 7.6 % | 0.30 % | 0.38 % | 0.83 % / 3.35 % |
| mesh, imported chart, 0.25 | 96 | L | 0.58 % | 18.9 % | 0.73 % | 1.14 % | 2.17 % / 5.70 % |
| mesh, linear, class sweep, 0.25 | 96 | R | 0.34 % | 11.5 % | 0.20 % | 0.73 % | 0.53 % / 2.37 % |
| mesh, linear, tilt sweep, object frame, 0.25 | 96 | A | 0.39 % | 5.1 % | 0.20 % | 0.91 % | 1.07 % / 3.91 % |
| **mesh, linear, tilt sweep, object frame, 0.25** | 96 | **R** | 0.29 % | 4.9 % | 0.20 % | 0.69 % | 0.29 % / 1.05 % |

### 4.4 Amendment of the selected mechanism (recorded before the protocol freeze and before any primary run)

The mechanism of 4.2 is kept and extended by what 4.3 showed to be necessary. Nothing here was tuned on a result of
the batch; all of it comes from the development harness above. The candidate of the primary evaluation is:

| Part | Rule | Why |
|---|---|---|
| Partition | Imported cell partition, built in the **object frame** (`frame="object"`): the mesh in its own coordinates, stretched by the symmetric stretch of the transform (rounded on a binary grid), without rotation and translation. | Brief 3B / 3D: the imported carrier partitions in the world at the construction pose, so the same object built at another pose gets other patches. In the object frame the partition is a function of the authored surface alone. Same patch count rule, same budget. |
| Chart | `chart="linear"` (4.2) with `sweep="tilt"`: per patch, sweep along the in-plane axis towards which the mean normal tilts least. | 4.3 item 6. A property of the patch in its rest frame; no shape is named. |
| Local frame | Unchanged: tangent = chart axis a of the normal class, projected off the normal. | The frame field stays as imported; a frame continuous across classes is still not in the mechanism. |
| Measure | Per-patch weight in u: node masses, node centroids, radiance evaluation and area-uniform draws take it (4.2). | Brief 3C, option 2. |
| Identity | `carrier.identity` (hash of everything that fixes partition, charts and bins, without the pose), `carrier.pose_hash()`, `carrier.pose_revision`, `carrier.rest_pose(shape)`. | Brief 3D: semantic identity apart from pose (audit 3.2). |
| Assembly | Node correspondence (4.2), with 4.3 item 3: a patch with several nodes at one point is not a member. | Physically compatible degrees of freedom only. |
| **Edge reconstruction (added)** | `assemble_values(..., reconstruct=True)`: on a lattice edge with no member on its other side, the node value becomes the linear extrapolation of the lumped values of the node and of the next node inwards, from their centroids to the node; where that changes the sign, zero. Applied before the joining. | 4.3 item 4. It uses two nodes of one patch, never crosses an edge, so creases, sides and materials are untouched. It is a reconstruction: it does not conserve the total flux exactly, and it amplifies node noise at open edges (variance factor 2.5 for equal variances of the two node values on the plain lattice); both are measured in the primary evaluation. |

Arms of the primary evaluation: the primitive carrier with the adopted readout (unchanged baseline); the imported
mesh carrier as received (reference frame, area chart, class sweep) with readouts L and A; the candidate with
readouts A and R. The candidate named in the verdicts is candidate + R; candidate + A is its component without the
added reconstruction. No further variant is evaluated.

Defaults in the package stay the imported behaviour (`chart="area"`, `frame="reference"`, `sweep="class"`,
`reconstruct=False`), so existing states, snapshots and the primitive path are unchanged; the `_section` correction of
4.3 item 7 is the one change to the default path (it differs only on measure-zero lines).

Still not in the mechanism, and reported where it limits a result: merging sliver patches, splitting layers of one
cell and class by connectivity, a frame field continuous across normal classes, any change of the angular lattice, a
chart without collapsed edges in the cells where three classes meet, a normal class that follows the shading normal
instead of the triangle.

