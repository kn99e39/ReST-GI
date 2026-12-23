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

### 4.5 Harness trials before the freeze (development, no result)

The experiment scripts were run at small scale before the protocol was committed. What they showed, and what was
changed because of it, all before the freeze:

- **Time stamp of 4.1.** The development run of 4.1 is dated "16:40" there; it preceded commit 2d232161 (16:15). The
  text above stays; this is the correction.
- **Chi-square bound.** The first draft of C4 asked for chi-square / dof in [0.9, 1.1]. On the plane fixture the
  statistic has 127 degrees of freedom, so its own standard deviation is sqrt(2 / 127) = 0.125, and the trial values
  (1.107, 1.135, 1.170, 0.846, imported and candidate alike) are inside one and a half standard deviations. The draft
  bound was wrong for small meshes. C4 now uses the distribution of the statistic: |chi-square / dof - 1| <=
  4 sqrt(2 / dof). With 2,000,000 draws a density error of 1 % on a 128-triangle mesh still moves the statistic by
  about 1.6, so the check keeps its power.
- **Joined nodes between patches of unequal extent.** The draft of C8 asked the reconstruction to read a linear field
  on the plane fixture F1 within 1e-9. F1 is scaled by 1.7, so its border cells are narrower (0.225) than the others
  (0.25). A joined node takes the summed moments over the summed measure, which is the field at the centroid of the
  joined measure; between patches of extents w1 and w2 that centroid is (w2 - w1) / 12 away from the node. The trial
  read 1.5e-3 where |grad f| (w2 - w1) / 12 = 1.3e-3. With equal extents (the same sheet unscaled, 16 full cells) the
  reconstruction reads the linear field to 9e-16. This is a property of the node-correspondence assembly as selected
  in 4.2, first order in the difference of neighbouring extents, and it is present wherever neighbouring patches differ
  in extent, which is the normal case on a general mesh. The mechanism is not changed. The exactness check is
  now made on a fixture with equal patches (F1e), and the unequal case is measured and reported with that estimate
  (F1). Lumped reading is off by |grad f| w / 12 at every patch border, so the joined value is still closer by the
  ratio (w2 - w1) / w.
- **Object size of the primitive sphere: the primitive rows of 4.1 and 4.3 are wrong.** The analytic sphere is the
  unit sphere scaled by its transform, the mesh has its radius in its vertices. The harness divided the object
  coordinates of both by the radius 0.5, so on the primitive sphere the field was evaluated at twice the intended
  argument (a field of twice the spatial frequency). This holds for `dev_sphere.py` and the harness run of 4.1 as well:
  the primitive rows of the tables in 4.1 and 4.3 (RMS 0.78 % and 1.08 %, max 23 %, pole cap 5.74 %, corner cap
  0.71 %) and the sentence "keeps 5.7 % RMS in the pole caps" in 4.1 describe that harder field, not the field the
  mesh rows were measured on. With the object size passed per carrier, the primitive sphere at 12 x 6 patches under
  the adopted readout reads the intended field A with RMS 0.49 %, max 12.5 %, pole cap 2.66 %, worst 12 degree cap
  3.67 %, edge step 0.00 % (trial at 5,120 triangles, first channel, three evaluation seeds). The pole concentration
  is there (pole cap 2.66 % against 0.49 % overall), at about half the size stated in 4.1. The mesh rows of those
  tables are not affected (identity pose, radius in the vertices). The selection of 4.2 did not rest on the size of
  the primitive pole error: it rests on the mesh requirement and on the mesh rows. The criteria K1 to K3 of 5.3
  compare with the primitive arm and were written while the wrong primitive numbers were believed; they are kept as
  written (the correction makes them harder for the candidate, not easier).
- **Object frame of the field on a reference-frame carrier.** The harness took "object coordinates" of a mesh point
  as its coordinates in the frame the carrier keeps its partition in. For the imported carrier that frame is the world
  at construction, so at a pose other than the identity the imported arm was handed a different field than the
  candidate (shifted and rotated by the pose; on one cube pose the field came close to zero and the relative error
  read 3,700). 4.1 and 4.3 used the identity pose and are not affected. Fixed: the field is evaluated in the frame of
  the mesh's own vertices under the stretch of the pose, for every carrier.
- **Poses of the fixtures.** The random pose of a fixture depended on which fixtures had run before it. Each fixture
  now has its own random stream.
- **Channels.** The field has three channels; the first carries the full spatial and angular variation. The sphere
  witness (5.3) and every edge-step number use the first channel; the RMS and maximum of C8 are over the three.
- **Primitive cube of the transport fixture.** Mitsuba's cube is a triangle mesh to the scene adapter, so the draft P0
  arm carried the cube with the imported mesh carrier. P0 now carries it as the analytic box (2 x 2 patches per face
  at patch size 0.35), like the analytic sphere.
- **Two walls of the fixture room faced outwards.** The back and the front wall of the first draft had their normals
  away from the room; a one-sided diffuse wall seen from behind is black, so the room of the probe was open at two
  ends in every arm and in the reference alike. Both now face inwards (the mean H band rises from 0.010 to 0.055).
- **GPU memory.** Three processes together filled the 16 GB and two of them died with "CUDA error: unknown error".
  Alone they run. The confirmatory runs use as many processes as fit in memory, not more.
- **Budget and noise of the transport fixture (one probe unit, arm C, pose rest, one state seed, against one reference
  seed, on the draft room with the two outward walls; no arm was compared).** A state at 32 launches of 2^22 packets per order takes 293 s; a reference unit 44 s.
  With the draft camera (64 samples per pixel) the physically traced band L2 was already 4.9 % (sphere) to 13.9 %
  (rest) off its reference band in relative RMSE on 4 x 4 blocks, and the H band 3.9 % to 7.2 %: the camera's own
  sampling noise, which is the same code in every arm, would have covered differences between carriers. The camera
  is cheap (3.4 s), so it now takes 1,024 samples per pixel (four passes of 256, because the records of one pass are
  kept in memory). The state budget is unchanged. The same unit in the final configuration (closed room, 1,024
  camera samples, two reference seeds): state 218 s, camera read 39 s; the two reference seeds differ by 0.5 % RMSE in
  every region, L2 is 0.7 % to 1.0 % off its reference band, and the H band of the probe arm is 1.3 % to 1.9 % off
  with a bias of -1.0 % to -1.5 % in every region, the walls included. The walls are rectangles in every arm, so that
  bias is not a property of a mesh carrier; whether P0 has it is part of the confirmatory runs.
- **Real-mesh probe: a patch that holds separate pieces of surface (`Cushions_0001`, patch 0.125, 106 patches in both
  arms; a probe of the harness at full scale, no criterion evaluated).** The first probe of the candidate gave a round
  trip of 97.6 % (by the point) and 98.8 % (with the triangle index) with chart differences up to 0.99, 98.7 % after
  rigid edits, and NaN for the constant radiance; the synthetic fixtures had shown none of this. Cause: the partition
  is cell by normal class and does not follow connectivity, so a cell of this object can hold pieces of surface that
  lie apart along the sweep axis. The linear chart then has an interval of u without area. Two defects followed, one
  in the package and one in the harness, and both were fixed before the freeze:
  - Package: a u node whose hat lies wholly in such an interval has mass zero. `FunctionalField.radiance` divided
    its (zero) moment by that mass, and 0 / 0 made every read NaN that touched the node with weight zero; the edge
    reconstruction and the spreading of a joined node could divide by a zero mass in the same way. Such a node
    carries no flux and no surface point has weight on it, so the three places now treat it as empty (commit
    c9cb66f1). The primitive path and the imported mesh path keep their bits (regression trial against 9ceb8c8c: every tensor bitwise equal;
    58 tests pass, 4 of them new in `tests/test_coflo_carrier_contract.py`, class `SeparatePieces`: one patch with
    two squares apart, a node without mass, surface points keep their address, a constant radiance reads as constant
    under L, A and R, deposited flux reads back finite).
  - Harness: the checks drew chart coordinates uniformly. 4.0 % of such draws on this object lie where the patch has
    no area; `points` returns the nearest piece edge for them, which is another address. Those coordinates address
    no surface point. The checks (C2, C5, C6, R2) now draw positions uniformly in the area of the patch with the
    carrier's own draw, which is the draw the transport uses, and C2 reports the share of the chart without area and
    the u nodes without mass. The view maps and the edge-step samples skip chart points without area. The NaN of a
    step was also lost in the running maximum of C5; it is now kept.
  After both fixes the same probe gives: round trip 100 % with max |dq| 1.6e-11 (both modes); rigid edits 100 %,
  max |dq| 1.6e-9, field difference 1.5e-13; a carrier rebuilt at the edited pose has the same identity and 100 % the
  same addresses; constant radiance within 7e-16; 2 of the 530 u nodes of the outgoing lattice are without mass and 7
  are below 1 % of the plain node mass. What stays as it is, in both arms: one patch and one lattice can span separate
  pieces of surface (the imported area chart has no interval without area, its coordinate jumps between the pieces
  instead). It is reported per object (5.5).
- **Real-mesh probe: patch areas, joined nodes and the edge step.** On the same object the median patch area is 14 %
  of the nominal cell face and the 5 % quantile is 0.09 % (the object is 0.50 x 0.35 x 0.50 at patch size 0.125, so most
  cells are cut by the surface). The node correspondence joins 386 of the 1,696 boundary nodes (23 %; 58 % on the
  sphere of F3): neighbouring patches of unequal extent along the sweep axis have no coincident nodes. Edge-step RMS
  in the probe: candidate L 3.5 %, A 3.2 %, R 2.7 %; imported L 4.0 %, A 2.9 %. The ratio that criterion R3 bounds by
  0.5 is 0.68 in this probe. R3 and the mechanism are left as written.
- **Real-mesh probe: where the edge step sits (`Sofa_0001`, patch 0.25, 256 patches in both arms; same kind of probe).**
  The second object gave: round trip and rigid edits 100 % for the candidate (max |dq| 1.2e-10), 2,660 of 4,096 boundary
  nodes joined (65 %), 0.3 % of the chart without area, no u node without mass; the imported carrier rebuilt at the
  edited pose has 419 patches instead of 256. Edge-step RMS: candidate L 4.5 %, A 4.4 %, R 3.9 %; imported L 4.4 %,
  A 4.3 %, R 3.8 %, while the median of the candidate under A and R is below 0.001 %. Split of the samples under R: two
  patches of the same normal class and sweep axis 0.57 % RMS (imported 0.89 %), same class and another sweep axis
  1.25 %, another normal class 8.4 % RMS with a median of 6.5 % in both arms; the last group holds 97 % (candidate) and
  96 % (imported) of the summed squares. The normals at the two sides of those samples are within a few degrees of
  each other (cosine 0.99 to 1.0), only 2 of 22,855 samples cross a crease of more than 10 degrees, and 2 of the 256
  patches hold more than one connected piece. So on this object the step at a patch boundary is, in both arms, a step
  between patches of different normal classes, which meet on the tightly rounded parts of the object; boundaries
  inside a class are close to continuous. The harness now reports this split, the median, and the patches with
  several pieces (C7, C8); no criterion uses them, and R3 stays as written.
- **Time of the object part.** The checks and maps take 5.6 min (candidate) and 7.6 min (imported) for the cushion,
  and 3.0 min and 3.9 min for the sofa.

## 5. Primary protocol (frozen before the confirmatory runs)

Correction to 4.4 (recorded here, the text above stays): the default readout `"assembled"` now joins corresponding
nodes of mesh faces (at 2d232161 it skipped mesh faces spatially), so the default path changes for mesh carriers in two
places, the `_section` correction and that assembly. Primitive carriers are unchanged (checked in E6).

Machine: local RTX 5080 (no server is named for this batch). Environment as in section 0. All moments of the field
harness are float64; transport states are float32 as in the package. Everything below was fixed before any
confirmatory run. The development runs (4.1, 4.3) and the harness trials of 4.5 are not results. Those trials ran the
scripts of this section into scratch folders and did show numbers that criteria of this section bound: the sphere
witness at 5,120 triangles, one transport unit of arm C, and the object part of E4 on both LR3 objects in both arms
(4.5 gives them). The criteria were written before those trials and none was changed after them; the confirmatory
runs compute everything again at the frozen revision into `results/coflo141/primary/`.

### 5.1 Arms

| Arm | Carrier | Readouts reported |
|---|---|---|
| P0 | primitive carrier (rect, box, sphere), unchanged | A (the adopted readout) |
| M0 | imported mesh carrier: `chart="area"`, `frame="reference"`, `sweep="class"` | L (as received), A |
| C | candidate: `chart="linear"`, `frame="object"`, `sweep="tilt"` | A (component), **R (the candidate)** |

L = lumped, A = assembled (node correspondence on mesh faces), R = A with the edge reconstruction. Lattices are the
canonical ones in every arm (outgoing 5 x 5 x 11 x 11, incident 7 x 7 x 7 x 7, nz = 4, nphi = 16). Nothing learned,
no capacity, no angular resolution, no sample budget and no patch size is tuned.

### 5.2 E1 Synthetic contract fixtures (`run_fixtures.py`)

Fixtures, each at a non-trivial pose (rotation and translation; F1 also scaled by 1.7). M0 runs the same checks; its
numbers are reported, the criteria are the candidate's:
F1 plane (flat sheet, 8 x 8 quads, scaled by 1.7: 49 patches of two extents); F1e the same sheet unscaled (16 equal
patches); F2 smooth open surface (height field 0.15 sin(2.3 x) cos(1.7 y), vertex
normals); F3 closed smooth surface (icosphere, 5,120 triangles, radius 0.5, patch 0.25); F4 creases (cube with face
normals); F4b smooth side with creased rims (capped cylinder, split vertices at the rims); F5 material discontinuity
(two coplanar sheets that share an edge, two surfaces); F6a two-sided sheet; F6b two surfaces coincident in space;
F6c one mesh with two parallel layers 0.05 apart inside one cell and class (outside the mechanism: reported).

| Check | Measurement | Criterion |
|---|---|---|
| C1 determinism | identity and chart tensors of C built at 5 poses | bitwise equal |
| C2 round trip | 200,000 addresses of surface points (patch and bin at random, position uniform in the area of the patch by the carrier's own draw, 4.5): address(rays(.)), with the triangle index of the point (what a ray hit supplies) and by the point alone. Also: the share of uniform chart draws that lie where the patch has no area, and the u nodes of the outgoing lattice without mass | with the triangle index: patch and bin equal 100 %, max abs dq <= 1e-7. By the point alone: reported. F6c reported. Chart share without area and nodes without mass: reported |
| C3 area | sum of patch areas against the mesh area | relative difference <= 1e-9 |
| C4 measure | node masses per patch; area-uniform draws binned by triangle (2,000,000 draws, chi-square per degree of freedom); a constant radiance read back | sums 1 within 1e-12; \|chi-square / dof - 1\| <= 4 sqrt(2 / dof) (4.5); constant within 1e-9 under L, A and R |
| C5 rigid edits | translation, rotation, both, 20 consecutive random edits, return to rest. After each: identity; addresses of fixed object points and directions; a field projected at rest and read at the moved points; node-correspondence tables; pose hash at return | identity unchanged; patch and bin equal 100 %, max abs dq <= 1e-7; field difference <= 1e-9 of its maximum; tables equal; pose hash equal at return; the chart object is the same object (no repartition) |
| C6 rebuild | a carrier built at the edited pose against the edited carrier | C: identity equal, addresses equal as in C5. M0: mismatch rate reported |
| C7 ownership | groups by surface, side and normal; F5 border; F6a sides; F6b surfaces; F6c layers with and without the triangle index; patches that hold more than one connected piece of surface | no group spans two surfaces, two sides, or two face normals; every address on its own surface and side; F6c and the patches of several pieces reported |
| C8 representation | smooth field (5.3, field A, object frame): RMS, maximum, edge step under L, A, R for M0 and C, with its median and its split by the normal classes and sweep axes of the two patches, by crease, by patch size and by patches of several pieces (4.5); on F1 and F1e a field linear in space | F1e: R reads the linear field within 1e-9; F1 reported against \|grad f\| (w2 - w1) / 12 (4.5); the rest reported |

### 5.3 E2 Sphere artifact witness (`run_repr.py`)

Sphere of radius 0.5; icosphere with 20,480 triangles and exact normals. Budgets: P0 12 x 6 = 72 patches; mesh arms at
patch size 1/3 (54 patches) and 0.25 (96 patches), which bracket the baseline. Two fields, both in the object frame:
field A (the development field of 4.1) and field B (`smooth_field_b`, not used before: other frequency, phase and axes,
committed with this protocol). Deterministic projection; evaluation at 400,000 points for each of the seeds 3, 4, 5
(the reported value is the mean; the spread is reported). All numbers are on the first channel (4.5). The sphere is at
a pose that is not the identity (rotation and translation), the same for every arm. Metrics: relative RMS; maximum; pole-cap RMS (12 degree caps
around +-y of the object frame, the lat-long poles); worst-cap RMS (the largest 12 degree-cap RMS over 2,562 cap centres
on the sphere); edge-step RMS and p99 (jump of the read radiance across patch edges with the truth jump removed).

| Criterion | Statement (candidate = C with R) | Holds for |
|---|---|---|
| K1 pole artifact | pole-cap RMS <= 0.25 x that of P0/A | both budgets, both fields |
| K2 not displaced | worst-cap RMS <= worst-cap RMS of P0/A | both budgets, both fields |
| K3 overall | RMS at 54 patches <= RMS of P0/A at 72 patches | both fields |
| K4 edge step | edge-step RMS <= 0.5 % and p99 <= 2 % (WL139D called 2 % steps visible; the adopted readout has 0.01 % on regular edges) | both budgets, both fields |
| K5 reduction | edge-step RMS <= 0.5 x that of M0/L at the same patch size | both budgets, both fields |

Reported without a criterion: the cost of the reconstruction under node noise (independent relative noise of 5 % on
every node moment, seeds 11, 12, 13: RMS of the read noise under A and R); the same metrics for C/A and M0/A; the
flux change of R (total of the reconstructed moments against the total of the state).

### 5.4 E3 Transport fixture with an independent reference (`run_transport.py`, `scene141.py`)

Closed diffuse room (3 x 3 x 2.4, rectangles in every arm, patch 0.5), a ceiling area light, a sphere (radius 0.5) and
a cube (edge 0.7) authored in their own frames and placed by rigid poses; pose "rest" and pose "edit" (both objects
moved and rotated).

| Arm | Sphere | Cube | Readouts |
|---|---|---|---|
| P0 | analytic sphere, 12 x 6 patches | analytic box, 2 x 2 patches per face | L, A |
| M0 | mesh, patch 0.25 | mesh, patch 0.35 | L, A |
| C | mesh, patch 0.25 | mesh, patch 0.35 | L, A, R |
| C54 | mesh, patch 1/3 | mesh, patch 0.35 | A, R |

The mesh arms share one physical scene (icosphere with 20,480 triangles, 12-triangle cube); P0 has the analytic shapes,
so each kind of scene has its own reference. The state is R = b_2 + ... + b_7, built with the physical operators only
(compiled Lambert response, sampled coupling): 32 launches of 2^22 packets per order, state seeds 141001 and 141002.
The camera (256 x 256; four passes of 256 samples per pixel, seeds 141100 to 141103, averaged) adds EMIT, L1 and L2
physically and reads H from R. Reference: Mitsuba
path integrator on the same camera rays, depth 8, 4,096 samples per pixel, seeds 141200 and 141201, split into EMIT,
n1, n2 and n3..8. At the edit pose the candidate keeps the carrier object and the operators constructed at rest and
takes the pose by `set_pose`; the other arms are constructed at the edit pose (the imported carrier has no other way
to keep its partition rule).

Metrics on the H band against the reference band n3..8, on images box-averaged over 4 x 4 pixels. Regions are sets of
blocks: "sphere" and "cube" are the blocks all of whose camera samples (16 per pixel) hit that object first; "rest"
the blocks none of whose samples hits an object; the remaining blocks (silhouettes) are reported without a criterion.
Reference of an arm = mean of the two reference seeds of its scene. Relative RMSE = RMS difference over the blocks of
the region and the three channels / mean reference there, averaged over the two state seeds; relative bias = mean H /
mean reference - 1. Noise floors: the same RMS difference between the two state seeds of one arm and readout
(state-seed floor), and between the two reference seeds.

| Criterion | Statement (candidate = C with R) | Holds for |
|---|---|---|
| T1 fidelity | region RMSE <= 1.10 x the region RMSE of P0/A + the state-seed floor of the candidate | sphere, cube, rest; pose rest |
| T2 edit | T1 at pose edit; identity, patch count and node-correspondence tables unchanged by the edit | pose edit |
| T3 flux | total moment of every order b_2 .. b_7 within 1 % of P0 (mean of the two seeds) | both poses |

Reported: the same metrics for M0 (L, A), C/A, C/L and C54; the patch counts of M0 at both poses; times of
construction, pose update, state build and readout; the camera-side bands L1 and L2 against their reference bands
(the same code in every arm); partition, chart coordinates and frames seen by the camera at both poses (768 x 768).

### 5.5 E4 Real mesh (`lr3_cache.py`, `run_lr3.py`)

LR3 (Bitterli living-room-3, TransGI conversion). The scene file is read once and not edited; its 24 meshes that are
not emitters (491,296 triangles) are rebuilt from their vertex arrays (world coordinates as loaded, so the object frame
of a mesh is the world at load) with stand-in diffuse materials, which no carrier operation reads; a surface is
two-sided where its material is two-sided and its mesh is not closed, as in the package adapter.

(a) Whole scene, patch size 0.25, M0 and C: patches, construction time, node-correspondence time and counts (members,
open edges), node-mass time, bytes of the chart tables, addresses per second with and without the triangle index.
(b) Scene camera (1280 x 720), 4 samples per pixel: every first hit on a carrier surface is addressed with its
triangle index and mapped back by `rays`. Criterion R1: at least 99.9 % of the hits come back within 1e-3 patch
sizes on the same surface, for C; M0 and addressing by the point alone are reported.
(c) Rigid edits of `Cushions_0001` (65,472 triangles, smooth, closed) and `Sofa_0001` (105,472 triangles), each
recentred on its bounding box and carried as one object (patch sizes 0.125 and 0.25): the sequence of C5 on 200,000
object points. Criterion R2: identity unchanged, patch and bin equal 100 %, max abs dq <= 1e-6 (float32 vertex data);
pose-update time reported. C2, C3, C4, C6 and C7 are reported for both objects, with the patch areas against the
nominal cell face, the share of the chart without area, the u nodes without mass and the share of boundary nodes that
the node correspondence joins (4.5).
(d) Field representation on both objects (field A in the object frame, scaled by the largest coordinate of the
object): RMS, maximum, edge step under L, A, R. Criterion R3: edge-step RMS of C/R <= 0.5 x M0/L on both objects; the
absolute values against the thresholds of K4 and the split of the edge step (C8) are reported.
(e) Transport: the fixture room of E3 with `Cushions_0001` (recentred, real size, its up axis turned to the room's,
at (-0.35, -0.2, 0.8); patch 0.125) in place of the sphere and the cube as in E3, arms M0 and C, pose rest, the
budgets, seeds, regions and metrics of E3. Criterion R4: region RMSE of C/R <= 1.10 x that of M0/L + the state-seed
floor of the candidate, for cushion, cube and rest (no primitive arm exists for this object).
(f) Budget. Criterion R5: patches of C <= 1.05 x patches of M0 at the same patch size, whole scene.

### 5.6 E5 Learned components (`run_learned.py`) and E6 canonical regression (`run_regression.py`)

E5. No training. On the candidate carrier of the fixture room: relation features (`form_factors`, `PatchGeometry`);
the WL139 Phase C generator of the diffuse scene (`results/coflo139/phase_c/area_generator_final.pt`) loaded and
applied to a source state (`global_incident`); which patch features change when the carrier takes the edit pose; the
WL139 medium kernel (`results/coflo139/phase_c/sss_kernel.pt`): its address features on the sphere before and after
the edit, and a forward pass. Reported: runs or fails, finiteness, shapes that depend on the carrier, and for every
learned parameter set whether it is tied to addresses of the carrier it was trained on. Both checkpoints were trained
on other scenes and other carriers: no fidelity of a learned component on the candidate carrier is claimed.

E6. The package tests (carrier contract, mesh carrier, surfaces, readout, scene state, package, transport B1, B2,
optical room) pass. On a primitive carrier (the P0 scene of E3) the tensors of `rays`, `address`,
`FunctionalField.radiance`, `assemble_values` and the radiance read from it, `AddressField.sample` and `form_factors`
are computed twice at 9ceb8c8c (before any WL141 change of the package) and once at the frozen revision, in separate
processes. Criterion E6: every tensor is bitwise equal between the revisions, or, where the base does not reproduce
itself bitwise on this GPU, differs by no more than the base differs from itself.

### 5.7 Verdicts

A verdict is SUPPORTED when every criterion listed for it holds, NOT SUPPORTED when a criterion that defines the claim
fails everywhere it is tested, and CONDITIONALLY SUPPORTED otherwise, with the failing condition named. No threshold is
changed after the runs.

| Verdict | Criteria |
|---|---|
| V1 pose-independent semantic carrier | C1, C5, C6, T2 (identity part), R2 |
| V2 general mesh ownership and parameterization | C2, C7, R1 |
| V3 physical measure correctness | C3, C4, T3 |
| V4 chart and pole artifact mitigation | K1, K2, K4, K5, R3 |
| V5 canonical transport compatibility | E6, T1, T2, R4 (E5 reported, not a criterion) |
| V6 preservation of the representation budget | K3, R5, lattice sizes unchanged |

The criteria are evaluated by `analyze141.py` from the raw outputs. For the verdict on the representation budget the
lattice sizes are those of 5.1 in every arm by construction.

### 5.8 Execution

Local RTX 5080. Raw outputs in `results/coflo141/primary/` (not tracked), reviewer package in `evaluation/141/`
(`report141.py`: one error scale for the known-field figures, 0 to 0.05 field units, and one for the H band of every
transport figure, 0 to 0.003 radiance units (about 5 % of the mean H band); one exposure). Every part runs one process at a time: one transport state
uses 9.5 GB of the 16 GB and keeps the GPU at 96 % (probe), so a second process does not fit. The chain is
`experiments/coflo141/run_all.sh` (order: E6, E1, E2, E4 scene, E4 objects, E5, E3, E4 transport, analysis, package);
it records the revision and the hashes of the LR3 cache and of the two checkpoints in `revision.txt`. pytest is not
installed in the project environment; the tests run with a pytest kept outside the repository.

## 6. Results of the confirmatory runs (2026-12-23, frozen revision 60f3631a)

The chain `experiments/coflo141/run_all.sh` ran once, from 19:09 to 21:56 on the local RTX 5080, on a clean tree at
60f3631a; every step ended with exit code 0 and none was repeated. Raw outputs: `results/coflo141/primary/` (not
tracked; `revision.txt` holds the revision and the hashes of the LR3 cache and the two checkpoints, `status` the step
times). Reviewer package: `evaluation/141/` (`index.html`, `index.pdf` with one figure per page, 13 figures,
`summary.json`, `manifest.json` with the sha256 of every package file and of the 54 raw files). No protocol amendment
was made.

### 6.1 Implementation fact

- The candidate carrier is `SurfaceSpec(kind="mesh", chart="linear", frame="object", sweep="tilt")` with the assembled
  readout plus edge reconstruction (`assemble_values(..., reconstruct=True)`), as selected in 4.2 and amended in 4.4;
  package revisions 18e4d044 and c9cb66f1 (4.5). The defaults of the package are still the imported behaviour: nothing
  in `coflo/` uses the candidate options unless a caller passes them, and `coflo/` does not import `experiments/`.
- Partition: cells of the patch size in the object's rest frame by dominant normal class. It is the partition rule of
  the imported carrier, taken in the object frame instead of the reference frame. It follows neither mesh edges nor UV
  seams nor connectivity.
- Identity: `carrier.identity` hashes the partition inputs without the pose; `pose_hash()` and `pose_revision` carry
  the pose. `set_pose` keeps the chart objects.
- What was not changed: the Global Generator, the training objectives, the angular lattice, the coupling budgets, the
  primitive carrier, `SceneState` (WL140 holds its edits), and no learned component was trained.

### 6.2 Measurement

Criteria (5.2 to 5.6), as evaluated by `analyze141.py`:

| Criterion | Result | Numbers |
|---|---|---|
| C1 determinism | holds, 10 of 10 fixtures | identity and chart tensors bitwise equal over 5 construction poses; the imported carrier has 5 identities and, on 9 of 10 fixtures, different patch counts per pose (e.g. F1 100, 61, 94, 86, 93) |
| C2 round trip | holds, 10 of 10 | 100 % with the triangle index and by the point alone, max abs dq <= 2.2e-12 |
| C3 area | holds, 10 of 10 | relative difference <= 3.3e-16 |
| C4 measure | holds, 10 of 10 | mass sums within 2.2e-16; chi-square per degree of freedom 0.978 to 1.221, each inside its bound; constant radiance within 8.9e-16 under L, A, R |
| C5 rigid edits | holds, 10 of 10 | patch and bin equal 100 % after translation, rotation, both, 20 consecutive edits and the return; max abs dq <= 2.2e-12; field difference <= 3.6e-13; identity, tables, chart objects and the pose hash at return unchanged; pose update 0.6 to 1.2 ms |
| C6 rebuild | holds, 10 of 10 | a carrier built at the edited pose has the same identity and 100 % the same addresses; the imported carrier: other identity, 0 % |
| C7 ownership | holds, 10 of 10 | no group spans two surfaces, sides or face normals; every address on its own surface and side. F6c (outside the mechanism): all 16 patches hold both layers, every point maps back with and without the triangle index |
| C8 linear field | holds (F1e) | R reads the linear field within 4.4e-16 on equal patches; on F1 (patches of two extents) 1.49e-3 against the estimate 1.28e-3 |
| K1 pole cap | holds, 4 of 4 | C/R 0.29 % (54) and 0.19 % (96) against P0/A 2.66 %, field A; 0.53 % and 0.33 % against 3.77 %, field B |
| K2 worst cap | holds, 4 of 4 | C/R 1.05 %, 1.04 % against 3.67 % (A); 1.24 %, 0.93 % against 4.41 % (B) |
| K3 budget | holds, 2 of 2 | RMS of C-54/R 0.468 % against P0 (72 patches) 0.490 % (A); 0.515 % against 0.671 % (B) |
| K4 edge step, absolute | **fails in 1 of 4** | C-54/R field A: RMS 0.538 % (bound 0.5 %), p99 2.011 % (bound 2 %). Holds for C-54 field B (0.482 %, 1.898 %) and for C-96 (0.263 %, 0.937 % and 0.244 %, 0.988 %) |
| K5 edge step, relative | holds, 4 of 4 | C/R 0.54 %, 0.48 %, 0.26 %, 0.24 % against M0/L 2.77 %, 2.76 %, 2.14 %, 2.05 % |
| T1 transport, rest | holds, 3 of 3 regions | H band RMSE of C/R against P0/A: sphere 1.36 % / 1.39 %, cube 1.88 % / 1.89 %, rest 1.38 % / 1.44 % (bounds 1.69 %, 2.27 %, 1.90 %) |
| T2 transport, edit | holds, 3 of 3 regions | sphere 0.89 % / 1.05 %, cube 1.16 % / 1.31 %, rest 1.15 % / 1.15 % (bounds 1.65 %, 1.70 %, 1.55 %); identity, patch count and tables of the candidate unchanged in both state seeds |
| T3 flux per order | holds | candidate against P0, orders b2 to b7: within +0.02 % (rest) and +0.09 % (edit); bound 1 % |
| R1 scene camera hits | holds | 3,686,362 hits addressed; 99.99997 % map back within 1e-3 patch sizes with the triangle index (imported 99.99995 %), 100 % by the point alone |
| R2 rigid edits, real objects | holds, 2 of 2 | cushion and sofa: 100 %, max abs dq 1.6e-9 and 1.2e-10, identity unchanged; rebuilt carrier 100 % the same addresses. Imported rebuilt at the edited pose: 83 instead of 106 and 419 instead of 256 patches |
| R3 edge step, real objects | **fails, 2 of 2** | C/R against M0/L: cushion 2.74 % / 4.03 % (ratio 0.68), sofa 3.91 % / 4.38 % (ratio 0.89); bound 0.5 |
| R4 transport, real object | **fails in 1 of 3 regions** | C/R against M0/L: cushion 1.20 % / 1.16 % (bound 1.42 %, holds), cube 1.64 % / 1.34 % (bound 1.57 %, fails), rest 1.18 % / 1.18 % (bound 1.44 %, holds) |
| R5 budget, whole scene | holds | 6,734 patches in both arms at patch size 0.25 (ratio 1.0) |
| E6 regression | holds | every tensor of the primitive path bitwise equal between 9ceb8c8c and 60f3631a, the base reproduces itself bitwise; 58 tests pass, 2 skipped |

Reported quantities that no criterion uses:

- **Sphere witness, other readouts.** Edge-step RMS on the icosphere at 96 patches, field A: M0/L 2.14 %, M0/A
  1.54 %, C/A 1.07 %, C/R 0.26 %. Maximum error: P0/A 12.5 %, M0/L 14.3 %, C-96/R 4.6 %. Read noise at 5 % node noise:
  P0/A 1.89 %, M0/L 2.2 %, C/A 2.0 %, C/R 2.15 % to 2.26 %. The reconstruction changes the flux by at most 4e-5.
- **Transport fixture, every arm (relative RMSE / bias / state-seed RMSE of the H band, rest pose).** P0/A: sphere
  1.39 % / -1.28 % / 0.13 %, cube 1.89 % / -1.50 % / 0.15 %, rest 1.44 % / -0.99 % / 0.19 %. M0/L: 1.32 % / -1.22 %,
  1.41 % / -1.16 %, 1.33 % / -0.90 %. C/R: 1.36 % / -1.25 %, 1.88 % / -1.48 %, 1.38 % / -0.97 %. C54/R: 1.37 %, 1.80 %,
  1.33 %. The two reference seeds differ by 0.45 % to 0.48 % (rest) and 0.56 % to 0.58 % (edit). Silhouette blocks
  (not a criterion): C/A 1.84 %, C/R 2.31 %, P0/A 1.82 %, M0/L 1.88 % at rest; 1.49 %, 1.68 %, 1.66 %, 1.60 % at edit.
- **Patch counts in the transport fixture.** P0 288, M0 330 at rest and 364 at edit, C 312 at both, C54 270. The cube
  has 24 patches in P0 and C and 42 (rest) or 76 (edit) in M0.
- **Time (one state, 32 launches of 2^22 packets for six orders, plus the camera read).** P0 46 s + 8 s; C 217 s to
  226 s + 31 s to 39 s; C54 355 s to 396 s + 33 s to 43 s; M0 551 s to 636 s + 25 s to 29 s. LR3 cushion room: C 204 s,
  M0 573 s.
- **LR3 whole scene (24 meshes, 491,296 triangles, patch 0.25).** Carrier build 1.7 s (C) and 1.4 s (M0); node
  correspondence 2.1 s and 6.8 s; 84,901 and 84,736 of 107,744 boundary nodes joined; chart tables 108 MB in both;
  8.9 M and 9.6 M addresses per second with the triangle index, 2.3 M by the point alone; 171 of 6,734 patches below
  1 % of the nominal area.
- **LR3 objects, patches.** Cushion (patch 0.125, 106 patches): median patch area 14 % of the nominal cell face, 16
  patches below 1 %; 26 patches (15.6 % of the area) hold more than one connected piece, up to 4; 4.0 % of the
  candidate's chart is without area, 2 of 530 u nodes are without mass and 7 below 1 % of the plain mass; 386 of 1,696
  boundary nodes joined (imported 464). Sofa (patch 0.25, 256 patches): median 69 %, 17 below 1 %; 2 patches of
  several pieces; 0.3 % of the chart without area, no node without mass; 2,660 of 4,096 joined (imported 2,264).
- **LR3 objects, where the edge step sits (readout R, RMS / median / share of the summed squares).** Sofa, candidate:
  same normal class and sweep axis 0.57 % / 0.000 % / 1.3 %; same class, other sweep axis 1.25 % / 0.07 % / 1.8 %;
  other normal class 8.44 % / 6.48 % / 96.9 %. Sofa, imported: same class 0.89 % / 0.000 % / 4.5 %; other class
  8.46 % / 6.53 % / 95.5 %. Cushion, candidate: 1.53 % / 0.07 % / 14.0 %; 2.11 % / 0.82 % / 15.3 %; other class
  4.24 % / 1.13 % / 70.7 %; edges at a patch of several pieces 3.98 % / 1.07 % / 78.9 %, edges between one-piece
  patches 1.59 % / 0.32 %. Cushion, imported: same class 1.74 % / 0.20 % / 29.3 %; other class 4.11 % / 1.17 % /
  70.7 %; several pieces 3.36 %, one piece each 2.16 %. No sample on the cushion and 2 of 22,855 on the sofa cross a
  crease of more than 10 degrees.
- **E5 learned components (interface runs).** On the candidate carrier of the fixture room (312 patches): relation
  features and form factors run and are finite; the WL139 Phase C generator (886,977 parameters) loads and runs, no
  parameter shape depends on the patch count; the medium kernel (6,144 addresses) runs, its rows sum to the albedo
  within 2.4e-7 and its address features do not change with the edit. After `set_pose` to the edit pose the patch
  features of the moved objects change by up to 0.78 (position), 1.54 (normal) and 1.53 (tangent); log area and
  response are unchanged; the features of static patches are unchanged. No fidelity of a learned component on this
  carrier was measured.

### 6.3 Observation

- Every address check of the candidate is exact to rounding on the ten fixtures and on both real objects, by the
  point alone as well as with the triangle index. The imported carrier is also exact as long as its carrier object is
  kept; it repartitions when it is rebuilt at another pose.
- The pole of the lat-long sphere is where the primitive carrier has its largest cap error (2.7 % to 3.8 %); the
  candidate has no such location (worst 12-degree cap anywhere on the sphere about 1.0 % to 1.2 %). Figures 05 to 07.
- On the smooth and the creased synthetic surfaces the edge step falls from lumped to assembled to reconstructed
  (e.g. F3 2.02 %, 1.07 %, 0.29 %; F4 4.00 %, 1.39 %, 0.29 %). On the two real objects it falls much less (cushion
  3.53 %, 3.18 %, 2.74 %; sofa 4.53 %, 4.43 %, 3.91 %) and the imported carrier with the same reconstruction is at
  the same level (2.69 %, 3.80 %).
- On the sofa the median edge step under A and R is below 0.001 % while the RMS is about 4 %: almost all of it is at
  edges between patches of different normal classes, in both arms. On the cushion, edges at patches that hold several
  pieces carry most of it.
- In the transport fixture the H band of every arm is below its reference by about 1 % to 1.5 % at rest and 0.5 % to
  1 % after the edit, the primitive arm included, and the arms differ from each other by less than that.
- The cube region of the cushion room is the one region where the candidate is outside its bound; there the imported
  carrier carries the cube with 42 patches and the candidate with 24, and the candidate's cube error (1.64 %) is
  close to the candidate's and the primitive arm's cube error in the fixture room (1.88 %, 1.89 %, both 24 patches).
- The reconstruction readout is worse than the assembled readout on silhouette blocks (2.31 % against 1.84 % at
  rest).
- A state on a mesh carrier takes 4.7 times (candidate) to 12 times (imported) the time of a state on primitives.

### 6.4 Interpretation (mine; not a frozen verdict)

- The persistence result does not depend on the chart: it comes from taking the partition in the object frame and
  from an identity without the pose. The chart and the readout changes are what the artifact criteria test.
- The step at normal-class boundaries of the sofa is the same in both arms and is not removed by joining nodes,
  because nodes of patches of different classes are joined only where they coincide and the two patches end there on
  a part of the surface that turns quickly. I did not separate the spatial from the angular part of that step; the
  runs do not say which it is.
- R3 compared the candidate's best readout with the imported carrier's plainest one and still failed; with the same
  readout on both the two arms are level on the real objects. So the edge-step gain of the candidate on real meshes
  is not shown, and the gain on the sphere should not be read as a property of general meshes.
- The R4 miss on the cube looks like a difference of patch count between the arms (24 against 42), not like a defect
  of the candidate's chart: the candidate's error on that cube matches the primitive arm's at the same count. This
  was not tested by a matched-count arm, so it is a reading, not a measurement.
- The -1 % bias of the H band in every arm, the primitive one included, is a property of the fixture or of the
  canonical pipeline at this budget, not of a carrier. It is not explained here.

### 6.5 Unresolved question

- What produces the step between patches of different normal classes on tightly curved parts of a real mesh, and
  whether it is spatial (the lattice does not follow the turning frame) or angular (the same world direction falls
  into different bins on the two sides).
- Whether a patch should be allowed to hold several connected pieces of surface (26 of 106 on the cushion). Both
  arms do; the candidate additionally leaves chart coordinates and nodes without area there.
- Whether the first-order offset of a joined node between patches of unequal extent (4.5, C8 on F1) matters at
  transport level; no transport fixture isolates it.
- The cost of addressing on mesh carriers (state time 4.7 to 12 times the primitive one) and why the 54-patch
  candidate is slower than the 96-patch one.
- The common -1 % bias of the H band.
- No learned component has been trained or validated on the candidate carrier.

### 6.6 Architecture verdict (frozen mapping of 5.7)

The rule of 5.7 is applied per place of test (fixture, field and patch count, region, object): a criterion that
fails in every place where it is tested makes the verdict NOT SUPPORTED.

| Verdict | Criteria | Outcome |
|---|---|---|
| V1 pose-independent semantic carrier | C1, C5, C6, T2 identity, R2: all hold | **SUPPORTED** |
| V2 general mesh ownership and parameterization | C2, C7, R1: all hold | **SUPPORTED** |
| V3 physical measure correctness | C3, C4, T3: all hold | **SUPPORTED** |
| V4 chart and pole artifact mitigation | K1, K2, K5 hold; K4 fails at 54 patches for field A; R3 fails on both real objects | **NOT SUPPORTED** (R3 fails in every place where it is tested) |
| V5 canonical transport compatibility | E6, T1, T2 hold; R4 fails in the cube region of the cushion room | **CONDITIONALLY SUPPORTED**; failing condition: the cube region against the imported carrier in the room with the LR3 cushion |
| V6 preservation of the representation budget | K3, R5 hold; lattice sizes equal by construction | **SUPPORTED** |

My own assessment, apart from the frozen verdicts:

- V2 holds by its criteria, but the measurements next to it (patches of several pieces, chart without area, nodes
  without mass, the F6c layers) show that ownership is correct per address while a patch is not always one piece of
  surface. I would read V2 as supported for addressing and open for what a patch means on a real mesh.
- V4 as a whole is not supported, and the split is: the pole artifact of the primitive sphere is absent (K1, K2),
  the edge step on smooth and creased synthetic surfaces is reduced (K5; K4 at 96 patches), the edge step on the two
  real objects is not reduced relative to the imported carrier with the same readout. In the brief's words the
  artifact is removed at the pole, reduced on regular surfaces, and unchanged at normal-class boundaries of real
  meshes.
- V5: the one failing region has a plausible cause outside the candidate (6.4), which this batch did not test.

Completion question of the brief: canonical CoFLO has, in the candidate, a local functional carrier whose coefficient
domains, addresses, measure and node correspondence stay the same under rigid transformations of a mesh, with physical
transport semantics preserved in the fixtures and fidelity within the frozen bounds against the primitive baseline. It
is not qualified on chart-boundary artifacts for real meshes, and its transport fidelity against the imported carrier
is conditional. The candidate is not adopted by this record: the package defaults are unchanged, and adoption, the
classification of this outcome and any successor are the owner's decision.

What remains before a relation-invalidation or Global-factor experiment (facts of this batch and of the audit in
section 3, no proposal):

- `PatchGeometry` gives the generator world-frame position, normal and tangent of patch centres; they change with the
  pose of a moved object although the carrier does not (E5).
- Relation quantities (form factors, open fraction) are scene relations and were not recomputed after the edit in
  E5; which of them an edit invalidates has not been measured.
- `SceneState` hashes partition and pose together and knows the readouts "lumped" and "assembled" only (section 3);
  its file is held by WL140.
- Address persistence was shown; that a Global factor can be reused across poses was neither tested nor claimed.

### 6.7 Reproducibility

- Revision 60f3631a on branch `Canonical_CoFLO` (worktree `C:/Projects/ReST-GI_wt141`), clean tree; base of the
  regression 9ceb8c8c. Environment of section 0: `external/8dna26/.venv-cu128`, local RTX 5080, Windows 11.
- Command: `PY=<venv python> PYTEST_LIB=<folder with pytest> bash experiments/coflo141/run_all.sh
  results/coflo141/primary evaluation/141`.
- Seeds: fixtures `default_rng([141, n])` and `[1410, n]`; sphere witness 3, 4, 5 and noise 11, 12, 13; transport
  states 141001, 141002, camera 141100 to 141103, references 141200, 141201; LR3 scene camera 141400.
- Inputs: LR3 cache `results/coflo141/lr3_meshes.npz` sha256 38b82a52...79e21; generator
  `results/coflo139/phase_c/area_generator_final.pt` 516f73ed...c133; medium kernel `sss_kernel.pt` 5bf2dfc1...4655
  (full hashes in `revision.txt`).
- Package hashes: `index.html` 13e3d2b1...a7c5, `index.pdf` 73b22a94...aeb1, `summary.json` 2b4623f4...beac; all in
  `evaluation/141/manifest.json`.
- Limitations: one scene family for transport (the fixture room); two real objects of one asset set (LR3), no BMW27
  object; one camera per scene; two state seeds and two reference seeds; the field harness uses a 5-node spatial and
  3-node angular lattice in float64 while transport states are float32 with the canonical lattices; time values are
  single runs on a machine that also drives a desktop. In figure 13 the label of the colour bar is cut at the right
  edge; its scale and ticks are complete.
