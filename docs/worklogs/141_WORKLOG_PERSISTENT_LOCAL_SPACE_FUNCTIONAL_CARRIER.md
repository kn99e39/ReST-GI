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
