# WL141A — UV-informed Surface Partitioning for the Persistent Local-space CoFLO Carrier

Append-only record. Verdicts are frozen where marked; the agent's own reading is labelled apart from them.

## 0. Start record

- Started 2026-12-23 23:10 (local) on the owner's brief (section 1, verbatim). The brief names the batch
  "WL141A (provisional)": a dependent follow-up of WL141, so the suffix form of AGENTS.md applies. 141A was unused in
  docs/worklogs, evaluation and experiments. The classification stays the owner's decision; the number is used as
  proposed until the owner says otherwise.
- Track: docs/RESEARCH_ROADMAP.md "Pose-invariant carrier, relation and Global-factor reuse track", the Geometry /
  Local-space Carrier line that WL141 opened. This batch changes how surface patches and their charts are built; the
  functional representation is not under investigation.
- Base revision: branch `Canonical_CoFLO` at 0cfc6d98 (WL141 results and package), worktree C:/Projects/ReST-GI_wt141.
  `origin/Canonical_CoFLO` is at the same commit. The WL141 confirmatory revision is 60f3631a.
- Integration state found at the start:
  - The WL141 candidate (`SurfaceSpec(chart="linear", frame="object", sweep="tilt")` with the reconstruction readout)
    is not adopted. The package defaults are the imported WL140 behaviour (`chart="area"`, `frame="reference"`,
    `sweep="class"`), and no central document names the candidate.
  - Branch `ecro_lr3_adapter` (main tree C:/Projects/ReST-GI) is at 92b1ceef and holds the WL140 commits a288a317 and
    51a48d73 (mesh carrier, state layout, scalable SceneState, harness). They are not merged into `Canonical_CoFLO`;
    the merge base of the two branches is 7b46deef. `Canonical_CoFLO` holds the WL140 mesh carrier files as handed
    over in 9ceb8c8c, not the WL140 state layout.
- Machine: local PC, RTX 5080 16 GB, Windows 11. Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6,
  numpy 1.26.4 (venv external/8dna26/.venv-cu128 of the main tree). No server is used unless the owner names one.
- Code of the batch: experiments/coflo141a/. Reviewer artifacts: evaluation/141A/. Raw output: results/coflo141a/
  (gitignored).
- Assets available on this machine: LR3 (`~/TransGI-Reproduction-data/scenes/living-room-3`, 35 OBJ meshes with
  texture coordinates), BMW27 (`results/ecro_bmw118b/scene_v2` of the main tree, PLY meshes of the WL118B export),
  Spaceship (`datasets/Spaceship`, 88 OBJ meshes, read-only).

## 1. Brief (frozen text)

```text
DIRECTION

WL141A (provisional) — UV-informed Surface Partitioning
for the Persistent Local-space CoFLO Carrier

Continue the Geometry / Local-space Carrier track established
by WL141.

Improve the construction of surface patches and their
parameterization using existing asset UV information wherever
it is useful.

This is a Geometry Partitioning batch, NOT a Functional
Representation redesign batch.


PURPOSE

WL141 successfully established pose-independent patch identity,
addressing, physical measure preservation and rigid-transform
invariance for general triangle meshes.

However, its object-local grid and dominant-normal-class
partitioning exhibit limitations on complex real meshes.

In particular:

- The LR3 cushion contains 26 multi-component patches out of
  106 patches.
- Several patches have very small physical support.
- Some chart regions and functional nodes have no surface area.
- Artificial normal-class boundaries introduce discontinuities
  even on geometrically smooth surfaces.
- The real-mesh edge-artifact qualification remains unresolved.

These findings motivate an improvement to the partition
construction algorithm, not reconsideration of CoFLO's
Functional Representation.

Production assets and existing scene datasets may already
provide useful surface parameterization information.

Avoid reconstructing this information from scratch when
existing UV data can be meaningfully reused.


CENTRAL INTENT

Can existing asset UV information, together with mesh geometry
and connectivity, improve the quality of persistent local-space
patches while preserving the established Canonical CoFLO
functional carrier contract?

The intended improvement is in how the domains of the
existing representation are constructed.

The representation itself is not under investigation.


1. CURRENT STATE & SOURCES

Read:

- AGENTS.md
- docs/Architecture.md
- docs/RESEARCH_CENTRIC_TOPIC.md
- docs/RESEARCH_ROADMAP.md
- WL139D
- WL141
- evaluation/141

Inspect the current canonical geometry and carrier interfaces,
including the WL140/WL141 mesh implementation.

WL141 confirmatory revision: 60f3631a.
Verify the actual current branch and integration state.

WL141's candidate must not be confused with an already adopted
canonical default.

Confirm the proposed batch number and coordinate any shared-file
changes with concurrent development sessions.

Relevant WL141 evidence:

- Pose-invariant semantic carrier: SUPPORTED.
- General mesh addressing: SUPPORTED.
- Physical measure correctness: SUPPORTED.
- Sphere pole mitigation: demonstrated.
- Real-mesh boundary artifact mitigation: NOT SUPPORTED.
- Canonical transport compatibility: CONDITIONALLY SUPPORTED.

With the same reconstruction readout, the real-object edge
errors of the imported and WL141 carriers remain comparable.

The purpose of this batch is not to repeat WL141 in its entirety.


2. SCOPE & INVARIANTS

Preserve:

- Canonical LOW + Single-flight + Global Factor architecture.
- Existing functional incident and outgoing state semantics.
- Patch–Angular Bin addressing semantics.
- Existing spatial and directional lattice contract and capacity.
- Intrinsic Operator, optical domain and material ownership.
- Source Encoding, Geometric Coupling and Global Generator
  interfaces.
- Physical integration measures and radiometric normalization.
- Pose-independent semantic patch identity.
- Object-local frame ownership and rigid-transform invariance.
- Existing qualified primitive paths.
- Historical checkpoints, source code and evidence.

Change ONLY:

- Surface partition construction.
- Use of existing asset UV information.
- Generation, repair or reconstruction of local charts.
- Carrier metadata needed by the new partition.
- Necessary chart-boundary correspondence.

The representation must consume the resulting patches through
its existing contract.

Do NOT tune:

- Neural network capacity.
- Global Generator architecture.
- Training objectives.
- Spatial or angular lattice resolution.
- Material parameters.
- Coupling budgets to conceal partition defects.

Do not change the existing material UV coordinates merely to
construct CoFLO patches. Transport parameterization may be
stored separately.


3. TASK & AGENT DISCRETION

A. Audit existing asset UV information

Inspect the UV availability and quality of the actual assets
used in LR3, BMW27 and other already available relevant scenes.

Distinguish:

- Missing UV data.
- Valid non-overlapping charts.
- Overlapping or mirrored islands.
- Tiled UVs.
- Internal chart folds or degeneracies.
- Extreme parameterization distortion.
- Multiple available UV channels.
- UV seams that do or do not correspond to physical boundaries.

Do not assume that overlapping texture UVs indicate poor
asset quality.

Determine which existing information can be reused for
transport-domain construction.

This audit is intended to guide implementation, not to become
a separate large dataset-analysis project.


B. Develop a UV-informed partition construction mechanism

Consider the following operating regimes within one coherent
partition-construction framework.

B1. Direct use of suitable existing UV data

Construct surface patches using suitable existing UV charts.

An existing UV island is not necessarily one CoFLO patch.
Subdivide or otherwise organize it according to the physical
surface support and the requirements of the existing carrier.

Do not interpret equal UV area as equal physical surface area.

B2. Partial reuse and reconstruction of existing UV data

Where the existing UV parameterization is unsuitable for
direct use, investigate whether useful information can still
be retained.

Examples include:

- Existing chart decomposition.
- Surface-to-UV correspondence.
- Valid subregions of a damaged or unsuitable chart.
- Existing seam information.
- Parameterization orientation.
- Useful local coordinate structure.

Repair, split, merge, reconstruct or reparameterize these
regions where appropriate.

An overlapping UV atlas does not necessarily require discarding
all its existing charts.

Distinguish chart identity and physical surface identity from
the raw 2D UV coordinates.

B3. UV-informed automatic parameterization

Even when automatic parameterization is necessary, investigate
using existing UV information as an initialization, constraint,
prior or source of reusable chart structure.

Do not automatically discard the original UV information
merely because a new transport parameterization must be created.

Existing seams need not be treated as mandatory constraints.
Retain useful structure and remove inappropriate restrictions
where justified by geometry and transport semantics.

B4. Geometry-only fallback

For meshes without useful UV information, provide a general
automatic surface partition / parameterization route.

This fallback must satisfy the same carrier contract as the
UV-informed routes.

The agent may select the actual algorithms, libraries and
data structures.

Do not implement four unrelated production frameworks.
Prefer a shared partition and chart construction pipeline
whose inputs and degree of UV reuse vary by asset condition.


C. Improve the geometric quality of patches

Address the observed WL141 limitations:

- Disconnected surface components sharing one functional patch.
- Extremely small physical patch support.
- Excessively distorted or sparsely occupied charts.
- Functional nodes without meaningful physical support.
- Artificial boundaries produced by absolute normal classes.
- Inadequate chart correspondence across smooth surfaces.

Consider surface connectivity, local curvature, physical area
and parameterization quality.

Prefer connected, nondegenerate surface domains where possible.

Do not force every patch to be a single triangle, an authored
mesh component, a UV island or an axis-aligned spatial cell.

Preserve genuine material boundaries, physical creases, distinct
surface sides and optical domain boundaries.

Do not use blanket smoothing as a substitute for a suitable
partition.


D. Preserve the physical carrier contract

The new partition must supply the current CoFLO carrier with
valid and consistent:

- Surface and patch identity.
- Local spatial coordinates.
- Physical surface position and inverse mapping.
- Local directional frames.
- Patch area and node integration measures.
- Sampling support.
- Boundary correspondence.

Existing UV coordinates may be non-area-preserving.

Ensure that physical surface area, chart Jacobians, node masses,
encoding, sampling and readout remain mutually consistent.

Where several UV islands overlap, distinct physical surfaces
must not silently share functional coefficient addresses.

UV seams are not automatically physical transport discontinuities.

Preserve valid cross-chart surface correspondence and account
for differences in local directional frames.

Do not solve these requirements by modifying the mathematical
meaning of the functional state.


E. Preserve persistent local-space ownership

Partition construction may be performed once in the object's
rest/local frame.

Rigid translation or rotation must not trigger repartitioning.

The existing semantic patch identity and coefficient-domain
meaning must remain stable after rigid edits.

World-space positions and frames may update without invalidating
the persistent local parameterization.

Partition construction cost is secondary to runtime quality
and downstream transport economics.

A more expensive one-time preprocessing algorithm is acceptable
if its resulting partition is useful and practical.


4. EXPERIMENT & CONTROLS

Use WL141 as the primary historical control.

Where another suitable imported mesh carrier is already available,
retain it as an additional comparison.

Evaluate the following representative fixtures:

- Sphere: preserve the demonstrated pole-artifact improvement.
- LR3 cushion: disconnected support and irregular chart coverage.
- LR3 sofa: normal-class boundary discontinuities.
- A representative hard-surface mesh from available production
  assets or BMW27.
- A representative scene-level carrier configuration.

Use synthetic controls only where needed to validate a new
ownership, measure or parameterization mechanism.

For comparisons:

- Keep functional lattice capacity unchanged.
- Compare at reasonably matched representation budgets.
- Report actual patch counts, including changes caused by the
  partition algorithm.
- Use the same readout when attributing gains to partition quality.
- Separate partition improvements from readout improvements.
- Use the same physical geometry, material and illumination.

Do not obtain an apparent improvement merely by increasing
patch density substantially.

The primary hypothesis concerns partition quality, not adaptive
representation resolution.

First perform inexpensive geometry and analytic-field comparisons.

If the candidate is promising and its carrier contract is valid,
proceed to a representative actual canonical transport check
within the same batch.

Do not launch a new training campaign.


5. EVIDENCE & EVALUATION

A. Geometric quality

Report:

- Patch count and physical area distribution.
- Extremely small patches.
- Disconnected-component count per patch.
- Chart distortion and degenerate regions.
- Unsupported or zero-measure functional nodes.
- Local frame variation.
- Boundary correspondence coverage.

B. UV utilization

For representative assets, report which strategy was used:

- Existing UV retained.
- Existing UV partially repaired or reused.
- UV-informed automatic parameterization.
- Geometry-only fallback.

Explain the specific reason for any discarded UV information.

Do not report arbitrary utilization percentages without a
meaningful definition.

C. Functional carrier compatibility

Verify:

- Address and inverse-mapping correctness.
- Physical measure consistency.
- Constant-field reconstruction.
- Flux conservation.
- Rigid-transform invariance.
- Appropriate ownership and boundary behavior.

D. Representation artifact witness

Reuse relevant WL141 analytic-field witnesses.

Compare the baseline and candidate partition under the same
functional representation and readout.

Measure:

- Spatial boundary error.
- Artificial normal-class boundary error.
- Errors associated with disconnected patches.
- Sphere pole and worst-region errors.
- Any newly introduced chart artifacts.

Distinguish an actual reduction in error from a displacement
of error to a different seam or chart boundary.

E. Canonical transport compatibility

Run a representative transport comparison through the existing
Canonical CoFLO interfaces.

Use existing learned components only where their contracts and
checkpoint compatibility are established.

If a checkpoint is incompatible with the new carrier, report
that limitation explicitly.

Do not silently reinterpret old coefficient addresses.

Do not present interface compatibility as demonstrated learned
transport fidelity.

F. Economics

Record:

- One-time partition construction time.
- Persistent carrier memory.
- Patch count and functional-state allocation implications.
- Rigid-pose update cost.
- Representative downstream addressing cost.

Do not make initial partition construction speed the primary
selection criterion.

Do not launch a separate GPU optimization campaign.

G. Qualitative evidence

Provide a concise reviewer package with:

- Partition visualization.
- Original UV and resulting transport charts.
- Local chart coordinates.
- Local frames.
- Disconnected and degenerate region visualization.
- Known-field error maps.
- Representative transport images.

Use consistent camera views and comparable visual scales.

The owner must be able to inspect the actual improvement,
especially on the cushion and sofa.


6. STOP CONDITIONS & DO NOT

Do not redesign CoFLO.

Do not modify Sender, Receiver, Global Factor, Intrinsic Operator
or the functional basis to compensate for partition defects.

Do not add scene-specific or primitive-specific rendering
workarounds.

Do not introduce manual UV corrections for individual test assets
as the production solution.

Do not require all input assets to have an ideal authored UV atlas.

Do not launch repeated full training or rendering campaigns
to validate preprocessing changes.

If the primary candidate cannot satisfy the existing carrier
contract without changing the functional representation,
stop that candidate and report the incompatibility.

Do not proceed to Relation redesign or Global-factor reuse
experiments in this batch.

Do not automatically adopt a candidate based solely on
geometric metrics.


7. TESTING & REPRODUCIBILITY

Use focused tests for changed geometry, parameterization,
ownership and measure contracts.

Preserve the relevant WL141 invariance checks.

Numerical validation should use physically meaningful tolerances.

Bitwise equivalence is not a research objective and must not
be imposed as a general regression requirement.

Avoid repeating unchanged historical tests at full experimental
budgets.

Declare the implementation strategy and comparison conditions
before primary evaluation.

Record the final revision, environment, asset provenance,
partition configuration and experiment commands.

Preserve baseline artifacts and negative results.


8. WORKLOG & LIVING DOCUMENTS

Maintain an append-only WL141A worklog.

Record:

- Existing UV findings.
- Selected partition mechanism.
- How existing UV information is reused during automatic
  parameterization.
- Geometric and carrier-quality measurements.
- Actual transport observations.
- Known limitations and unsupported asset conditions.

Keep the candidate integrated with the canonical package
interfaces without introducing dependencies on experiments/.

Do not overwrite concurrent sessions' work.

Do not change the central architecture to declare this
partition mechanism adopted before the owner's review.


9. FINAL REPORT

Separate:

Implementation Fact:
What partition and parameterization mechanisms were implemented?

Measurement:
What changed under comparable representation budgets?

Observation:
How do the partitions and artifact maps actually look?

Interpretation:
Which improvements originate from partition construction,
and which are attributable to other mechanisms?

Unresolved Question:
What asset conditions or carrier limitations remain?

Architecture Verdict:
Is the candidate suitable for adoption as the persistent
local-space partition construction mechanism?

Reproducibility:
Revision, environment, assets, configuration and evidence paths.

Explicitly distinguish:

- UV reuse capability.
- Geometric partition quality.
- Functional carrier correctness.
- Actual transport fidelity.

Do not claim that a visually cleaner partition automatically
improves learned light transport.


COMPLETION CONDITION

This batch is complete when we can answer:

"Can UV-informed surface partition construction materially
improve the geometric quality of CoFLO's persistent local
patches, including on complex production meshes, while preserving
the established Functional Representation and carrier contract?"

A valid negative result is also a completed investigation.

The goal is to establish a suitable partition mechanism
before subsequent Relation and Global-factor reuse work,
not to reopen the design of CoFLO itself.
```

## 2. Scope, coordination and what is touched

- Number: 141A as proposed by the brief (section 0). No other folder or worklog uses it.
- Concurrent sessions. The WL140 session (main tree, branch `ecro_lr3_adapter`, LabServer69) stated that it does not
  edit `coflo/geometry/mesh.py`, `coflo/geometry/surfaces.py`, `coflo/transport/readout.py` or
  `coflo/physical/mesh_scene.py`; a later merge of `ecro_lr3_adapter` into `Canonical_CoFLO` keeps the
  `Canonical_CoFLO` version of the carrier files. This batch works only in the worktree C:/Projects/ReST-GI_wt141 and
  does not touch `coflo/transport/layout.py`, `scene_state.py` or any other WL140 file.
- Files of the batch:
  - new `coflo/geometry/atlas.py` (the partition mechanism), `tests/test_coflo_atlas.py`;
  - `coflo/geometry/mesh.py`: `MeshData.uv` (optional texture coordinates; ignored by the grid partition);
  - `coflo/geometry/surfaces.py`: `SurfaceSpec.partition` (`"grid"` default, `"atlas"`), `SurfaceSpec.atlas` (options),
    carrier tensors `patch_chart` / `patch_smooth`; the identity of a grid carrier is unchanged (it does not read the
    texture coordinates);
  - `coflo/transport/readout.py`: node correspondence for atlas charts (section 4.4);
  - `coflo/physical/mesh_scene.py`: the texture coordinates of a Mitsuba mesh are passed on in `MeshData`;
  - `experiments/coflo141a/` (harness; imports the WL141 harness `experiments/coflo141`, which is not edited).
- Not touched: Sender, Receiver, Global factor, intrinsic operators, functional basis, lattice sizes (5 x 5 spatial,
  11 x 11 angular), measures, material texture coordinates, package defaults, central documents.
- The package has no dependency on `experiments/` and no new third-party dependency (numpy and torch only).

## 3. Asset UV audit (brief A), development state

Tool: `experiments/coflo141a/uv_audit.py` on the meshes cached by `mesh_cache.py` (vertex arrays as Mitsuba loads
them). The primary run repeats it (E0); the figures below are the development run and are not results of the batch.

- LR3 (24 non-emitter meshes, 491,296 triangles, 176.4 m2): every mesh has one UV channel. 74.6 % of the area has a
  degenerate UV triangle (zero UV area: unassigned or collapsed coordinates). 24.7 % lies in mirrored islands. 99.9 %
  of the UV seam length lies on smooth surface, not on a physical boundary. Two meshes are tiled beyond [0, 1].
  `Cushions_0001` is unwrapped as 2,046 stacked islands of 32 triangles each (a per-quad unwrap); `Sofa_0001` has
  degenerate UV on its whole surface. Usable as a transport chart: the floor, the picture and few others.
- BMW27 (141 meshes, 682,550 triangles, 488.4 m2, PLY export of WL118B): no UV channel, and no vertex normals on the
  car shell.
- Spaceship (86 meshes): a UV channel on every mesh, degenerate on all of it.
- Other TransGI scenes cached for the audit (bathroom2, dining-room, living-room, living-room-2): 69-82 % of the area
  with degenerate UV.
- One UV channel per mesh reaches the carrier (Mitsuba exposes one `vertex_texcoords`); multiple channels cannot be
  audited through this path.

Reading for the mechanism: on these production assets the asset UV is a valid transport chart on a minority of the
surface. A framework that needs a good atlas would not run on them; the regime without usable UV is the main case.

## 4. Mechanism (brief B, C, D, E), recorded before the primary evaluation

### 4.1 One pipeline, four regimes

`coflo/geometry/atlas.py` builds, once and in the rest frame of the mesh, connected *charts* with a 2D parameter per
triangle, and cuts every chart into patches. The carrier consumes a patch through the sweep chart of the imported
carrier with (a, b) the chart parameters: u linear in a, v the conditional area fraction along b, area element exact
for any non-degenerate parameterisation (the rest-frame area per parameter area of a triangle replaces the slope
factor of a projected triangle). So the quality of a parameterisation decides how regular a chart is, never whether
the measure is right. The regimes of the brief are the kinds of chart of this one pipeline:

| Brief | Kind | When |
|---|---|---|
| B1 direct use | `uv` | a whole UV island is a valid chart: non-degenerate, one orientation, stretch within `max_anisotropy` / `max_scale` (3) of its mean metric, no overlap with itself |
| B2 partial reuse / repair | `uv_part` | the triangles of an island outside those bounds are left out (polar caps, squeezed parts); a left-out part is tried once more as an island of its own, whole or not at all |
| B3 UV-informed automatic | `uv_axis` | a planar sheet without a valid UV chart takes the authored UV direction as its in-plane axis |
| B4 geometry only | `geometry`, `packed` | everything else: no UV, degenerate UV, overlap, per-quad fragments |

Rules that follow from the carrier contract:

- A UV seam is not a boundary: islands are only what is joined across UV-continuous edges, and automatic charts ignore
  seams. Physical boundaries are mesh borders, winding flips, split shading normals and, on a mesh without vertex
  normals, dihedral angles above 30 degrees.
- Stacked or mirrored islands are separate charts, so points with the same UV never share an address.
- Scale, offset, tiling and rotation of an unwrap do not matter: an island is normalised by the root of its
  log-Euclidean mean metric.
- A UV chart smaller than one nominal patch whose border is mostly seam on smooth surface is not kept (reason
  `fragment`): the surface continues across the seam, and a patch bounded by it would be a fragment.
- Every reason for UV left out is recorded per triangle: `no_uv`, `degenerate`, `anisotropy`, `scale`, `overlap`,
  `fragment`, `unused`.

### 4.2 Automatic charts and patches

- Zones. A triangle is *curved* when its normal turns more than 30 degrees over one patch size, else *flat*; the line
  between a flat and a curved zone bounds charts. No patch then holds a flat face together with part of the rounding
  next to it.
- A smooth sheet whose normals stay within 5 degrees is one planar chart with its own in-plane grid.
- Any other sheet is cut by the dominant-normal class of its triangles, as the imported carrier does, with two
  differences. (1) Classes and grid are those of the *frame of the body* (the connected piece of mesh): the rotation
  that aligns the normals of the body with the axes as well as a rotation can (maximum of the area-weighted fourth
  powers of the normal components, reached from the object frame by plane rotations with their exact optimum), used
  only when it aligns the normals materially better than the object frame (`frame_gain` 0.05). (2) The connected parts
  of a class are separate charts, and the connected parts of a grid cell are separate patches, so a patch is one piece
  of surface.
- All class charts of a body share the cells of one grid, so the patches on the two sides of a class line lie in the
  same cell, sweep along the axis they share (the tilt rule of WL141, per patch) and meet node on node.
- A cell part below a quarter of the nominal patch is merged into the neighbouring patch of its chart with the longest
  common border (never beyond twice the nominal patch). Whole charts below that support (bolts, trim) that share an
  object-grid cell and a normal class are laid side by side in one parameter plane and form one `packed` patch, the
  only kind of patch that holds separate pieces.
- Frames: the tangent is the direction of increasing a, a property of the rest frame; in a class chart it is one axis
  of the body frame projected off the normal.

Nothing depends on the pose. A rigid edit changes only the rigid map from the rest frame to the world
(`SurfaceCarrier.set_pose`); identity, patches, charts and node correspondence stay.

### 4.3 Development path (measurements of development runs, not results of the batch)

Witness: smooth field A, readout R, relative edge step RMS / interior RMS; patch size 0.25 (sofa), 0.125 (cushion).

- Probes on the WL141 candidate C first. The edge step of the sofa sits in patches that contain part of a rounding
  (normal turn of 5 degrees or more); the frame turn at class lines explains part of the sofa step and none of the
  cushion step.
- First automatic rule: clusters of normals within a 50 degree cone, every chart with a grid of its own. Sofa 388
  patches 1.53 % / 0.48 % against C 256 patches 3.91 % / 0.63 % (C at 364 patches: 3.41 %); cushion 81 patches
  2.09 % / 1.00 % against C 106 patches 2.74 % / 1.32 %. On simple smooth shapes it lost to C: icosphere 78 patches
  0.69 % against 96 patches 0.28 %; rounded box 157 patches 1.31 % against 94 patches 1.05 %. Cause found on an
  identical partition: charts with independent grids share no nodes along their common line, and a chart-wide sweep
  axis lets patches meet the line in a point.
- Second rule: dominant-normal classes on one shared grid in the object frame, per-patch sweep axis. Sofa 392 patches
  1.33 % / 0.42 %, icosphere 72 patches 0.41 %, rounded box 138 patches 0.78 %; cushion worse than C (68 patches
  3.24 %; 105 patches 3.02 %). Cause: the cushion is one pillow modelled about 45 degrees off the object axes, so the
  normals of its two large faces lie on a class line.
- Final rule (4.2): the same in the frame of the body. Cushion 75 patches 1.41 % / 0.84 % (112 patches 1.47 %), sofa
  392 patches 1.34 % / 0.43 % (286 patches 1.99 %); controls modelled along the object axes are unchanged.
- Known losses kept as they are: icosphere 0.41 % against 0.28 % (72 against 96 patches), capped cylinder 0.48 %
  against 0.26 % at 66 patches each (the step at the creased rim is larger, cause not established).
- Tried and removed: zone lines as patch boundaries inside a chart instead of chart boundaries (no gain); a
  turn-aware support for whole charts (inflated the patch count of small curved objects); the cone rule itself, so
  that one automatic rule remains.
- Not implemented: flattening by a global solve (LSCM-type unfolding of a curved sheet), stitching of per-quad
  islands into larger UV charts, and a mortar-type correspondence across charts with different grids. Each needs
  either a sparse solver in the package or a new readout element; the first two would raise the share of UV that is
  reused on assets such as the LR3 cushion.

### 4.4 Carrier integration and a defect found on the way

- Node correspondence (`coflo/transport/readout.py`). Nodes of one smooth atlas chart are joined when their
  rest-frame positions agree within 2 % of the node spacing and their frames within 0.05 rad; other nodes follow the
  rules of WL141. Positions and frames of atlas nodes are taken in the rest frame of the chart.
- Defect: the first version compared world positions, so the tables of a torus changed after a rigid edit (control
  U4, check C5). Found by the synthetic control, fixed by the rest-frame comparison above before any primary run.
- Texture coordinates are material inputs; they are read, never written.

## 5. Primary protocol (declared before the confirmatory runs)

Everything below is fixed by the commit that precedes the runs. Development figures above were obtained with the same
harness and fixtures; the confirmatory runs repeat everything from that commit.

### 5.1 Arms and budget rule

| Arm | Carrier | Readout |
|---|---|---|
| M0 | imported mesh carrier (`chart="area", frame="reference", sweep="class"`) | L |
| C | WL141 candidate (`chart="linear", frame="object", sweep="tilt"`), the historical control | R |
| U | atlas (`partition="atlas", frame="object"`), asset UV passed | R |
| G | atlas with `use_uv=False` (attribution of the UV) | R |
| Um | U at the ladder patch size whose patch count is closest to that of C | R |
| Cm | C at the ladder patch size whose patch count is closest to that of U | R |

Ladder: nominal patch size x 2^(k/8), k = -8..8 (the larger size on a tie). Lattice, readout code, fields and seeds
are the same in every arm. Comparisons that carry a criterion are made in the two *matched pairings* (Um against C)
and (U against Cm); a pairing whose patch counts differ by more than 15 % is not matched and its criteria count as
not established. Actual patch counts are reported everywhere.

### 5.2 Experiments

- E0 `uv_audit.py`: LR3, BMW27, Spaceship. Reported.
- E1 `run_controls.py`: 20 synthetic controls, U1-U10 (unwrap regimes) and G1-G9 (geometry), arm U with C beside it.
- E2 `run_objects.py sphere`: the WL141 sphere witness (fields A, B) with P0 (analytic sphere 12 x 6), C, G on the
  icosphere and U on a latitude-longitude sphere with its unwrap, at 54- and 96-patch nominal sizes.
- E3 `run_objects.py objects`: LR3 cushion (patch 0.125), LR3 sofa (0.25), BMW27 car shell (0.25); arms M0, C, U, G,
  Um, Cm; geometric quality, contract, field witness (A, B), maps for the figures.
- E4 `run_scene.py`: LR3 and BMW27 whole scenes at patch 0.25, arms C and U.
- E5 `run_room.py`: canonical transport in the WL141 room fixture (same transport, readout, camera code and seeds as
  WL141 R4: 32 launches of 2^22 packets, depth 8, 4 x 256 spp, reference 4,096 spp, state seeds 141001 / 141002,
  reference seeds 141200 / 141201). Rooms: `cushion` (the room of WL141 R4) and `sofa` (the LR3 sofa at its own size).
  Arms C, U and Cm (matched on the object), readouts A and R.
- E6 regression (`run_regression.py`): `python -m unittest` on tests/test_coflo_carrier_contract,
  test_coflo_mesh_carrier, test_coflo_surfaces, test_coflo_readout, test_coflo_atlas.

### 5.3 Criteria

Contract thresholds are those of WL141 (protocol 5.2 / 5.5 of the WL141 worklog), unchanged.

- A1 (E1): in every control the kind of chart that holds most of the area is the declared `expect`; in U7 no pair of
  points with the same UV on the two stacked islands has the same patch.
- C1-C7 (E1, arm U, every control): C1 identity and chart tensors equal over five construction poses; C2 round trip
  equal for every sample and |dq| <= 1e-7 (with the triangle and by point); C3 area error <= 1e-9; C4 node masses sum
  to one within 1e-12, chi-square of area-uniform draws within its bound, constant field within 1e-9; C5 rigid edit:
  addresses equal, |dq| <= 1e-7, field <= 1e-9, identity, correspondence tables and chart objects kept, pose hash
  returns; C6 a carrier rebuilt at the edited pose has the same identity and addresses; C7 no joined group spans
  surfaces or sides and every address lies on its own surface and side.
- O1 (E3, arms U and G, every object): round trip maps back for >= 99.9 % of the samples (both modes); C3 and C4 as
  above (C4 with 500,000 area-uniform draws instead of 2,000,000: the triangle lookup of a dense mesh is the cost);
  C5 with |dq| <= 1e-6; C7.
- S1 (E2): G and U keep the pole improvement of WL141: pole RMS <= 0.25 x that of P0 and worst-cap RMS <= that of P0
  (WL141 K1, K2), both budgets, both fields.
- Q1-Q4 (E3, each object, each matched pairing, atlas arm a against grid arm g):
  Q1 patches with several pieces: a <= g, and no more of them than `packed` patches in a;
  Q2 share of patches below 5 % of the nominal patch area: a <= g;
  Q3 share of lattice nodes that hold less than 0.25 % of the measure of their patch: a <= g;
  Q4 share of patch-edge samples on smooth surface whose tangent turns by more than 45 degrees: a <= g.
- W1, W2 (E3, each object, each matched pairing, fields A and B, readout R): W1 edge step RMS of a <= that of g;
  W2 (no displacement) interior RMS of a <= 1.10 x that of g and edge step p99 of a <= 1.10 x that of g.
- R1 (E4): camera hits map back for >= 99.9 % (both modes) in arm U; the rigid edit keeps identity, patch count and
  correspondence tables. R5 (E4): patches of U / patches of C <= 1.15 at the same patch size.
- T1 (E5, each room, baseline C and, where it exists, Cm): for the object regions and the rest of the image,
  RMSE of U (readout R) <= 1.10 x RMSE of the baseline (readout R) + the state-seed RMSE of U (the form of WL141 R4).
  T2: every traced flux order of U within 1 % of the baseline's.
- E6: all tests pass.

### 5.4 Verdicts (mapping fixed here)

| Verdict | Statement | Inputs |
|---|---|---|
| V1 | UV reuse capability: valid UV is reused, invalid UV is left out for a recorded reason, per the declared regimes | A1 |
| V2 | Geometric partition quality is better than the WL141 candidate at a matched patch count | Q1-Q4 |
| V3 | The functional carrier contract holds on the new partition | C1-C7, O1, R1, E6 |
| V4 | The representation artifact witness is reduced, not displaced | S1, W1, W2 |
| V5 | Canonical transport is compatible with the new partition | T1, T2 |
| V6 | The gain is not bought with patch count | R5 and the matched pairings |

SUPPORTED: every input holds. For V2 and V4, PARTIALLY SUPPORTED: the inputs hold on the cushion and the sofa in both
pairings but not on the car shell (or S1 fails while W1, W2 hold). Otherwise NOT SUPPORTED. A criterion on an
unmatched pairing is "not established" and prevents SUPPORTED. No verdict adopts the candidate.

### 5.5 Execution

One chain, `experiments/coflo141a/run_all.sh <raw> <package>`, one GPU process at a time on the local RTX 5080
(construction and witness runs are minutes; E5 is about one hour). Raw output in `results/coflo141a/primary`,
reviewer package in `evaluation/141A`. `analyze141a.py` evaluates exactly the criteria above; `report141a.py` only
presents.

### 5.6 Harness trials before the freeze (development, no result of the batch)

Run on 2026-12-24 between 01:10 and 02:00 with the final mechanism, to prove the harness and to size the chain:

- All synthetic controls: every contract check passed on arm U. The control "U8 island over itself" was first
  declared as `uv_axis`; a spiral is not planar, so its automatic charts are `geometry`, and the declaration was
  corrected before the freeze (the point of the control, UV left out for `overlap`, is unchanged). Control G9 (a
  rounded box modelled at an angle) was added for the frame of the body.
- Joined node groups now span atlas charts along class lines by design (4.2), so C7 is evaluated on surfaces and
  sides, as its text in 5.3 says; the number of groups that span charts is reported.
- Cushion, all arms: C 106 patches, U 75, Um 111 (patch 0.0964), Cm 86 (patch 0.1487). Scenes at patch 0.25: LR3
  C 6,734 / U 7,142 patches, BMW27 C 17,897 / U 18,713. Sofa room and cushion room run end to end at reduced
  sampling.
- Cost found: the 2,000,000-draw measure check takes 93 s on the 65,472-triangle cushion (triangle lookup), hence the
  500,000 draws of O1; the orthographic view maps of the figures take 1 to 2 minutes per arm, so they are written for
  C, U, Um and Cm only and at 256 pixels. The contract checks of E3 run on U and G, the arms O1 is about.
- `python -m unittest` on the five modules of E6: 53 tests pass.

Expected duration of the chain on the local RTX 5080: about two hours (E3 and E5 about 45 to 60 minutes each).

## 6. Execution record of the primary chain

Freeze commit b03ccb4e (mechanism, harness and sections 0 to 5). Raw output `results/coflo141a/primary`; every step and
its exit code is in `results/coflo141a/primary/status`.

| Time (2026-12-24) | Event |
|---|---|
| 02:00 | Chain started (`run_all.sh`), revision b03ccb4e, tree clean. E6 (53 tests pass), E0, E1 (02:00 to 02:05), E2 (02:05 to 02:11) finished with exit code 0. |
| 02:11 | E3 started. Cushion and sofa: all six arms finished. Car shell: arms M0 and C finished (02:33). |
| 02:35:08 | The PC stopped without a shutdown, about two minutes into the car-shell arm U. |
| 03:38 | The owner restarted the PC. Windows event log: Kernel-Power 41 with BugcheckCode 0 and EventLog 6008 for 02:35:08; no memory dump, no WHEA record, no display-driver error and no resource-exhaustion warning between 02:20 and 02:36. |
| 03:41 | Resume with the unchanged commands of `run_all.sh` for the steps after E3 (wrapper script outside the repository, same status file): E4 LR3 (03:41 to 03:42), E4 BMW27 (03:42 to 03:43), E5 cushion room (03:43 to 04:07), E5 sofa room (04:07 to 05:05), all exit code 0. The order of E3 (rest) and E4 / E5 is therefore exchanged; no step depends on another's output. |
| 05:05, 05:11 | Two staged diagnostic runs of the car-shell arm U (each stage logged to disk before the next; committed memory of the process capped at 30 GB by a Windows job object; a watchdog on host memory; the CUDA allocator of the process capped). |
| 05:15 | Amendment 1 (below). |

What the diagnostics found (`E3_car_shell_diagnostic*.stages.log`): construction, quality, C2, C3, C4 and C7 of the
car-shell arm U need at most 1.3 GB of GPU memory and seconds. The rigid check C5 needs 10.0 GB (it projects a field on
the 1,307 patches in float64: 5.7 GB per field). The witness then holds three such fields at once (the projected field
and its A and R reads), 17 GB, and `run_arm` keeps the A and R fields of field A while field B is evaluated, about
28 GB in all on a 16 GB card. The arms M0 and C of the car shell (1,185 patches) had run the same way, about 26 GB, with
the excess in the driver's shared system memory; their witness took 198 s and 137 s. The stop of the PC came in this
regime, in the arm with the largest demand. Whether the regime caused the stop is not established: the event log
records only an unexpected power loss. Host memory was not near exhaustion in the diagnostics (41 GB free at the
17 GB point).

Correction to section 5.2: the synthetic controls are 19 (U1 to U10, G1 to G9), not 20.

### Amendment 1 (execution only, memory): order of the witness on the car shell

Recorded 2026-12-24 05:15, before any car-shell result of arms U, Um or Cm existed.

- Change: `run_objects.py --lean` (off by default). The witness evaluates field B before field A and one readout at a
  time, dropping each read field once its numbers are taken (`lib141a.witness(keep="last")`), so that at most the
  projected field and one read field are resident (11.4 GB at 1,307 patches). Fields, samples, seeds, readouts,
  criteria and thresholds are unchanged; every readout is evaluated with its own seeded samples, so the order cannot
  enter the numbers.
- Applied to: the car-shell arms U, Um and Cm only. The cushion, the sofa and the car-shell arms M0 and C keep their
  primary results, run in the original order.
- Guards on the run (not part of the harness): committed process memory capped at 30 GB, CUDA allocator capped at 90 %
  of the card, host-memory watchdog.
- Check: the cushion arm U was run again with `--lean` and compared number by number with its primary result
  (`results/coflo141a/primary/amendment1_check`, 316 numbers of quality, contract and witness). Every number of quality
  and witness agrees within a relative 1.4e-13. Three numbers differ more in relative terms: the C5 field residuals
  (2.3e-14, 1.2e-13 and 9.1e-13 against a criterion of 1e-6 / 1e-9), which are round-off sums that differ from run to
  run and are not touched by the amendment. The first comparison script tested relative differences only and stopped
  on these three; the test was restated as "relative 1e-9 or absolute 1e-11" and passed. This is a property of my check
  script, recorded here; no criterion of section 5 is involved.

## 7. Implementation fact

- Mechanism: `coflo/geometry/atlas.py` and the option `partition="atlas"` of the mesh carrier, as described in section 4
  and committed at b03ccb4e. The functional state, the patch and direction-bin addressing, the lattice, the intrinsic
  operator, the source encoding, the coupling, the Global generator and every measure are untouched. The analytic
  primitive carriers and the WL141 candidate (`chart="linear", frame="object", sweep="tilt"`) are unchanged and remain
  available; the atlas is an option, off by default.
- Harness: `experiments/coflo141a/` (audit, controls, objects, scenes, rooms, regression, analysis, report). After the
  freeze the harness changed only by Amendment 1 (`lib141a.witness(keep=...)`, `run_objects.py --lean`; section 6).
- Nothing in `docs/Architecture.md` or any other central document was changed. No candidate is adopted.
- All runs: local RTX 5080 (16 GB), revision b03ccb4e, environment of section 0. No server was used.

## 8. Measurement

Source of every number: `results/coflo141a/primary` evaluated by `analyze141a.py` into `evaluation/141A/summary.json`.
Percentages of field errors are relative to the field's scale (order 1). "C" is the WL141 candidate.

### 8.1 E0, asset UV audit

| Scene | Meshes | With UV | Triangles | Degenerate UV | Kept as chart | Fragment | Mirrored | Seam length on smooth surface |
|---|---|---|---|---|---|---|---|---|
| lr3 | 24 | 24 | 491,296 | 74.6 % | 24.7 % | 0.0 % | 24.7 % | 99.9 % |
| bmw27 | 141 | 0 | 682,550 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| spaceship | 86 | 86 | 455,924 | 100.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % |

LR3: 43.5 of 176.4 square metres of mesh area carry a UV the mechanism keeps; 131.6 are rejected as degenerate and 1.3
as fragments. BMW27 has no UV. Spaceship has UV on every mesh and all
of it is degenerate.

### 8.2 E1, synthetic controls (19 controls; A1 and C1 to C7 hold in every one)

| Control | Declared | Found | Patches U / C | Several-piece patches U / C | Edge step U / C | Interior RMS U / C |
|---|---|---|---|---|---|---|
| U1 flat sheet, authored unwrap | uv | uv | 16 / 16 | 0 / 0 | 0.004 % / 0.004 % | 0.093 % / 0.093 % |
| U2 smooth open surface, authored unwrap | uv | uv | 49 / 50 | 0 / 0 | 0.008 % / 0.062 % | 0.085 % / 0.090 % |
| U3 tiled unwrap, unequal axes | uv | uv | 49 / 50 | 0 / 0 | 0.008 % / 0.062 % | 0.084 % / 0.090 % |
| U4 torus, periodic unwrap | uv | uv | 112 / 184 | 0 / 0 | 0.072 % / 0.649 % | 0.210 % / 0.291 % |
| U5 sphere, latitude-longitude unwrap | uv_part | uv_part | 64 / 96 | 0 / 0 | 0.323 % / 1.123 % | 0.297 % / 0.419 % |
| U6 unwrap with a squeezed quarter | uv_part | uv_part | 49 / 50 | 0 / 0 | 0.012 % / 0.062 % | 0.096 % / 0.090 % |
| U7 two islands stacked, one mirrored | uv | uv | 16 / 16 | 0 / 0 | 0.027 % / 0.004 % | 0.094 % / 0.093 % |
| U8 island over itself (spiral) | geometry | geometry | 8 / 8 | 0 / 0 | 0.003 % / 0.002 % | 0.077 % / 0.077 % |
| U9 constant UV | geometry | geometry | 36 / 50 | 0 / 0 | 0.003 % / 0.062 % | 0.084 % / 0.090 % |
| U10 rounded box, six planar islands | uv | uv | 138 / 94 | 0 / 0 | 0.980 % / 1.049 % | 0.573 % / 0.549 % |
| G1 flat sheet, scaled pose | geometry | geometry | 49 / 49 | 0 / 0 | 0.004 % / 0.004 % | 0.107 % / 0.110 % |
| G2 closed smooth (icosphere) | geometry | geometry | 72 / 96 | 0 / 0 | 0.411 % / 0.279 % | 0.343 % / 0.396 % |
| G3 creases (cube) | geometry | geometry | 24 / 24 | 0 / 0 | 0.345 % / 0.309 % | 0.703 % / 0.702 % |
| G4 creased rims (capped cylinder) | geometry | geometry | 66 / 66 | 0 / 0 | 0.478 % / 0.260 % | 0.366 % / 0.373 % |
| G5 rounded box, no unwrap | geometry | geometry | 138 / 94 | 0 / 0 | 0.782 % / 1.049 % | 0.420 % / 0.549 % |
| G6 two surfaces sharing an edge | geometry | geometry | 16 / 16 | 0 / 0 | 0.004 % / 0.004 % | 0.093 % / 0.093 % |
| G7 two-sided sheet | geometry | geometry | 16 / 16 | 0 / 0 | 0.005 % / 0.005 % | 0.100 % / 0.100 % |
| G8 two layers in one mesh | geometry | geometry | 32 / 16 | 0 / 16 | 0.004 % / 0.597 % | 0.093 % / 0.512 % |
| G9 rounded box modelled at an angle | geometry | geometry | 138 / 188 | 0 / 4 | 0.610 % / 0.889 % | 0.383 % / 0.554 % |

### 8.3 E2, sphere witness (S1 holds in all eight rows)

| Field, arm-budget | Patches arm / C | Pole RMS arm / P0 / C | Worst cap arm / P0 / C | Edge step arm / C | Interior RMS arm / C | S1 |
|---|---|---|---|---|---|---|
| A G-54 | 54 / 54 | 0.285 % / 2.661 % / 0.293 % | 0.988 % / 3.673 % / 1.048 % | 0.548 % / 0.538 % | 0.457 % / 0.468 % | holds |
| A G-96 | 72 / 96 | 0.192 % / 2.661 % / 0.190 % | 0.755 % / 3.673 % / 1.042 % | 0.377 % / 0.263 % | 0.325 % / 0.376 % | holds |
| A U-54 | 34 / 54 | 0.309 % / 2.661 % / 0.293 % | 1.266 % / 3.673 % / 1.048 % | 0.740 % / 0.538 % | 0.515 % / 0.468 % | holds |
| A U-96 | 64 / 96 | 0.244 % / 2.661 % / 0.190 % | 0.586 % / 3.673 % / 1.042 % | 0.324 % / 0.263 % | 0.297 % / 0.376 % | holds |
| B G-54 | 54 / 54 | 0.537 % / 3.768 % / 0.532 % | 1.237 % / 4.409 % / 1.243 % | 0.504 % / 0.482 % | 0.515 % / 0.515 % | holds |
| B G-96 | 72 / 96 | 0.332 % / 3.768 % / 0.330 % | 0.860 % / 4.409 % / 0.929 % | 0.354 % / 0.244 % | 0.362 % / 0.390 % | holds |
| B U-54 | 34 / 54 | 0.487 % / 3.768 % / 0.532 % | 1.547 % / 4.409 % / 1.243 % | 0.962 % / 0.482 % | 0.629 % / 0.515 % | holds |
| B U-96 | 64 / 96 | 0.364 % / 3.768 % / 0.330 % | 0.926 % / 4.409 % / 0.929 % | 0.407 % / 0.244 % | 0.364 % / 0.390 % | holds |

### 8.4 E3, objects

| Object | Triangles | M0 | C | U | G | Um (size) | Cm (size) | O1 U | O1 G |
|---|---|---|---|---|---|---|---|---|---|
| cushion | 65,472 | 106 | 106 | 75 | 75 | 111 (0.0964) | 86 (0.1487) | True | True |
| sofa | 105,472 | 256 | 256 | 392 | 392 | 243 (0.3242) | 386 (0.1928) | True | True |
| car_shell | 99,488 | 1185 | 1185 | 1307 | n/a | 1161 (0.2726) | 1322 (0.2293) | True | n/a |

Chart kinds of arm U (share of area): cushion 99.8 % geometry charts and 0.2 % UV-axis chart (the asset UV is rejected
as fragments); sofa 100 % geometry charts (the asset UV is degenerate); car shell 98.8 % geometry charts and 1.2 %
packed charts (no UV). On the cushion and the sofa the arms U and G therefore produce the same partition and the same
numbers.

Matched pairings (atlas arm / grid arm in every cell):

| Object | Pairing (atlas vs grid) | Patches | Matched | Several-piece patches | Packed | Below 5 % nominal | Nodes below 0.25 % | Tangent turn > 45 deg | Q1 Q2 Q3 Q4 | Field A edge RMS | A edge p99 | A interior RMS | Field B edge RMS | B interior RMS | W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cushion | Um vs C | 111 / 106 | True | 0 / 26 | 0 | 0.90 % / 32.08 % | 0.00 % / 0.26 % | 16.8 % / 29.4 % | y y y y | 1.28 % / 2.81 % | 5.62 % / 11.72 % | 0.77 % / 1.32 % | 0.88 % / 2.04 % | 0.59 % / 0.88 % | True |
| cushion | U vs Cm | 75 / 86 | True | 0 / 19 | 0 | 2.67 % / 19.77 % | 0.00 % / 0.05 % | 16.3 % / 33.3 % | y y y y | 1.44 % / 2.73 % | 6.04 % / 11.34 % | 0.84 % / 1.42 % | 0.95 % / 1.48 % | 0.58 % / 0.94 % | True |
| sofa | Um vs C | 243 / 256 | True | 0 / 2 | 2 | 0.82 % / 14.84 % | 0.00 % / 0.00 % | 4.4 % / 20.8 % | y y y y | 2.37 % / 3.90 % | 11.50 % / 15.37 % | 0.67 % / 0.63 % | 1.39 % / 2.98 % | 0.47 % / 0.53 % | True |
| sofa | U vs Cm | 392 / 386 | True | 0 / 0 | 0 | 3.57 % / 0.52 % | 0.00 % / 0.00 % | 3.4 % / 17.7 % | y N y y | 1.38 % / 3.39 % | 6.84 % / 15.01 % | 0.43 % / 0.55 % | 0.95 % / 2.46 % | 0.37 % / 0.43 % | True |
| car_shell | Um vs C | 1161 / 1185 | True | 38 / 290 | 104 | 31.09 % / 41.27 % | 0.00 % / 0.09 % | 9.3 % / 9.1 % | y y y N | 2.10 % / 2.23 % | 9.74 % / 10.55 % | 0.88 % / 0.98 % | 1.49 % / 1.60 % | 0.69 % / 0.79 % | True |
| car_shell | U vs Cm | 1307 / 1322 | True | 28 / 294 | 87 | 27.70 % / 36.01 % | 0.01 % / 0.06 % | 9.4 % / 8.1 % | y y y N | 2.12 % / 2.33 % | 9.32 % / 10.15 % | 0.82 % / 0.96 % | 1.63 % / 1.84 % | 0.64 % / 0.76 % | True |

Every arm:

| Object | Arm | Patches | Build s | Chart MiB | Edge RMS A (R) | Interior RMS A (R) | Several-piece | Below 5 % nominal |
|---|---|---|---|---|---|---|---|---|
| cushion | M0 | 106 | 0.31 | 15 | 3.94 % | 1.64 % | 26 | 34 |
| cushion | C | 106 | 0.17 | 15 | 2.81 % | 1.32 % | 26 | 34 |
| cushion | U | 75 | 1.32 | 34 | 1.44 % | 0.84 % | 0 | 2 |
| cushion | G | 75 | 0.56 | 34 | 1.44 % | 0.84 % | 0 | 2 |
| cushion | Um | 111 | 1.33 | 35 | 1.28 % | 0.77 % | 0 | 1 |
| cushion | Cm | 86 | 0.19 | 15 | 2.73 % | 1.42 % | 19 | 17 |
| sofa | M0 | 256 | 0.26 | 25 | 4.37 % | 0.74 % | 2 | 38 |
| sofa | C | 256 | 0.27 | 25 | 3.90 % | 0.63 % | 2 | 38 |
| sofa | U | 392 | 1.12 | 59 | 1.38 % | 0.43 % | 0 | 14 |
| sofa | G | 392 | 0.94 | 59 | 1.38 % | 0.43 % | 0 | 14 |
| sofa | Um | 243 | 1.09 | 56 | 2.37 % | 0.67 % | 0 | 2 |
| sofa | Cm | 386 | 0.34 | 27 | 3.39 % | 0.55 % | 0 | 2 |
| car_shell | M0 | 1185 | 0.27 | 21 | 2.66 % | 1.01 % | 290 | 489 |
| car_shell | C | 1185 | 0.28 | 21 | 2.23 % | 0.98 % | 290 | 489 |
| car_shell | U | 1307 | 4.13 | 59 | 2.12 % | 0.82 % | 28 | 362 |
| car_shell | Um | 1161 | 1.81 | 58 | 2.10 % | 0.88 % | 38 | 361 |
| car_shell | Cm | 1322 | 0.77 | 22 | 2.33 % | 0.96 % | 294 | 476 |

### 8.5 E4, whole scenes at patch 0.25

| Scene | Patches C / U | Ratio | Several-piece patches C / U | Below 1 % of nominal area C / U | Below 10 % C / U | Carrier build s C / U | Correspondence s C / U | Chart tensors MiB C / U | Camera hits that map back, U |
|---|---|---|---|---|---|---|---|---|---|
| LR3 | 6,734 / 7,142 | 1.061 | 500 / 100 | 171 / 174 | 684 / 618 | 1.7 / 7.0 | 2.0 / 2.2 | 112 / 259 | 1.0000000 with the triangle, 0.9999997 by point |
| BMW27 | 17,897 / 18,713 | 1.046 | 4,681 / 2,447 | 1,844 / 1,823 | 6,399 / 5,975 | 2.5 / 6.8 | 8.0 / 10.2 | 141 / 383 | 1.0000000 in both modes |

LR3 arm U: 533 charts; area by chart kind 43.5 UV, 0.25 UV-axis, 132.4 geometry, 0.32 packed. BMW27 arm U: 5,162
charts, of which 2,695 packed; area 466.6 geometry, 21.8 packed. The rigid edit of one object (LR3 walls, BMW27 floor)
keeps identity, patch count and correspondence tables in both arms; the pose update takes about 1 ms. R1 and R5 hold.

### 8.6 E5, canonical transport in the room fixture (readout R, two state seeds, reference 4,096 spp)

| Room | Baseline | Region | U RMSE | Baseline RMSE | U seed floor | Bound | Holds | Flux orders U / baseline - 1 |
|---|---|---|---|---|---|---|---|---|
| cushion | C | cushion | 1.19 % | 1.17 % | 0.14 % | 1.43 % | True | -0.02 -0.02 -0.02 -0.02 -0.01 -0.01 % |
| cushion | C | cube | 1.64 % | 1.60 % | 0.22 % | 1.99 % | True | -0.02 -0.02 -0.02 -0.02 -0.01 -0.01 % |
| cushion | C | rest | 1.21 % | 1.19 % | 0.16 % | 1.47 % | True | -0.02 -0.02 -0.02 -0.02 -0.01 -0.01 % |
| cushion | Cm | cushion | 1.19 % | 1.37 % | 0.14 % | 1.65 % | True | +0.01 +0.01 +0.02 +0.02 +0.03 +0.04 % |
| cushion | Cm | cube | 1.64 % | 1.60 % | 0.22 % | 1.99 % | True | +0.01 +0.01 +0.02 +0.02 +0.03 +0.04 % |
| cushion | Cm | rest | 1.21 % | 1.22 % | 0.16 % | 1.51 % | True | +0.01 +0.01 +0.02 +0.02 +0.03 +0.04 % |
| sofa | C | sofa | 1.87 % | 1.73 % | 0.26 % | 2.16 % | True | -0.01 -0.02 -0.03 -0.05 -0.07 -0.09 % |
| sofa | C | rest | 1.57 % | 1.65 % | 0.23 % | 2.04 % | True | -0.01 -0.02 -0.03 -0.05 -0.07 -0.09 % |
| sofa | Cm | sofa | 1.87 % | 1.56 % | 0.26 % | 1.98 % | True | -0.03 -0.04 -0.06 -0.08 -0.10 -0.13 % |
| sofa | Cm | rest | 1.57 % | 1.54 % | 0.23 % | 1.92 % | True | -0.03 -0.04 -0.06 -0.08 -0.10 -0.13 % |

Object patch counts: cushion room C 106, U 75, Cm 86; sofa room C 256, U 392, Cm 386. T1 and T2 hold in both rooms
against both baselines.

### 8.7 E6

53 focused tests pass (`run_regression.py`, five modules).

## 9. Observation

1. On the cushion the atlas removes the patches made of several pieces (0 against 26 at a matched count) and the small
   patches (0.9 % against 32.1 % below 5 % of the nominal area), and the edge step of the known field falls from 2.81 %
   to 1.28 % (field A; 2.04 % to 0.88 % for field B). The partition figure `04_partition_cushion.png` shows a regular
   grid that follows the body of the cushion where the candidate shows slivers at the seams of its projection classes.
2. On the sofa the edge step falls from 3.90 % to 2.37 % (Um against C) and from 3.39 % to 1.38 % (U against Cm). At the
   nominal size the atlas has 14 patches below 5 % of the nominal area where the matched candidate has 2: Q2 fails in
   that pairing (3.57 % against 0.52 %).
3. On the car shell, which has no UV, the atlas has 28 to 38 several-piece patches against 290 to 294 and fewer small
   patches (27.7 to 31.1 % against 36.0 to 41.3 %), but about 30 % of its patches are still below 5 % of the nominal
   area, 87 to 104 of its charts are packed charts of tiny parts, and the share of patch edges where the tangent turns by
   more than 45 degrees is not lower (9.3 % against 9.1 %, 9.4 % against 8.1 %): Q4 fails in both pairings. The field
   witness changes little (edge step 2.10 % against 2.23 %, 2.12 % against 2.33 %).
4. On the sphere the pole result of WL141 is kept (S1), but the atlas's edge step is higher than the candidate's at the
   96-patch size (0.377 % and 0.324 % against 0.263 %, field A) and its patch counts are lower (72 and 64 against 96).
   The icosphere (G2) and the capped cylinder (G4) controls show the same: edge step 0.411 % against 0.279 % and 0.478 %
   against 0.260 %.
5. Canonical transport: in the cushion room the three arms are within noise of each other on the cushion region (U
   1.19 %, C 1.17 %, Cm 1.37 %). In the sofa room the atlas arm has the highest error on the sofa region (U 1.87 %, C
   1.73 %, Cm 1.56 %), inside the declared bound. `19_transport_room_sofa.png` shows where: bright blocks at the inner
   corners of the armrests in arm U that the other arms do not have. All three arms share the bright band at the
   contact of the sofa and the floor.
6. Cost: the atlas builds in 1.1 to 4.1 s per object against 0.2 to 0.8 s, and 7 s against 1.7 to 2.5 s for a scene;
   its chart tensors take 2.3 to 2.8 times the memory (259 against 112 MiB on LR3, 383 against 141 MiB on BMW27). The
   patch count at the same nominal size is 4.6 to 6.1 % higher at scene level, 29 % lower on the cushion, 53 % higher
   on the sofa and 10 % higher on the car shell.
7. Real-asset UV: none of the three witness objects takes its partition from the asset UV. The UV path is exercised by
   the synthetic controls U1 to U7 and U10 and by 43.5 square metres of LR3 at scene level.

## 10. Verdicts by the frozen mapping (section 5.4)

| Verdict | Result | Inputs |
|---|---|---|
| V1 UV reuse capability | SUPPORTED | A1 holds in the 19 controls |
| V2 geometric partition quality at a matched count | NOT SUPPORTED | Q2 fails on the sofa (U against Cm); Q4 fails on the car shell (both pairings); the other 21 of 24 Q entries hold |
| V3 functional carrier contract | SUPPORTED | C1 to C7, O1, R1, E6 |
| V4 artifact witness reduced, not displaced | SUPPORTED | S1, W1, W2 on every object and pairing |
| V5 canonical transport compatible | SUPPORTED | T1, T2 in both rooms, both baselines |
| V6 gain not bought with patch count | SUPPORTED | R5 (1.061, 1.046) and all six pairings matched |

No verdict adopts the atlas. PARTIALLY SUPPORTED is not available for V2: the mapping requires the cushion and the sofa
to hold in both pairings.

## 11. Interpretation (my reading; not part of the frozen verdicts)

- The four things the brief asks to keep apart come out differently. UV reuse capability: the mechanism does what was
  declared on constructed unwraps, and the available assets give it almost nothing to reuse on curved objects (LR3
  cushion and sofa UV is fragmented or degenerate, BMW27 has none, Spaceship's is degenerate). The improvement seen on
  the cushion and the sofa is the geometric atlas, not the UV. Geometric partition quality: clearly better on the
  cushion, better on most measures on the sofa and the car shell, with two declared measures that are not better.
  Functional carrier correctness: holds everywhere it was tested. Actual transport fidelity: not improved in either
  room; on the sofa it is numerically worse than both baselines while inside the bound.
- The known-field witness and the transport result do not contradict each other: the witness isolates the
  representation of a smooth field on the object, where patch edges dominate; in the rooms the error of the object
  region (1.2 to 1.9 %) is of the same size in all arms and includes features common to them (the contact band), and an
  edge improvement of about one percentage point of a smooth field is not visible in it. A cleaner partition did not by itself give better
  transport here.
- V2 fails on two specific measures. The sofa Q2 failure is 14 small patches at the nominal size that the matched
  candidate does not have; the car-shell Q4 failure is a tangent-turn share that the atlas does not reduce on a shell
  with many small creased parts. I have not examined where the 14 patches lie.
- The sphere loss in the edge step comes with a lower patch count in the atlas arm (72 and 64 against 96); the sphere
  experiment has no pairing at an equal count. The capped cylinder has the higher edge step at an equal count (66
  against 66), so the count does not explain all of it.

## 12. Unresolved

1. Whether the armrest-corner error of the sofa room in arm U is a chart-boundary effect of the atlas, and whether it
   persists at other patch sizes.
2. The 14 sub-5 % patches of the sofa at the nominal size, and the 28 to 31 % of small patches that remain on the car
   shell.
3. The edge step on closed smooth bodies (sphere, cylinder) at an equal patch count.
4. Chart memory 2.3 to 2.8 times that of the candidate and the build time; neither was optimised.
5. The witness at car-shell size needs more than the card's memory in the original order (section 6); the stop of the
   PC at 02:35 is not explained.
6. No asset with a usable UV on a curved object was available, so UV reuse on a real curved asset is untested.
7. Not covered: learned transport (no training ran), dielectric and medium domains, Spaceship beyond the UV audit, the
   Global generator.

## 13. Architecture verdict and reproducibility

- Architecture: unchanged. The atlas partition exists as an option of the mesh carrier and is not the default. Whether
  it is adopted, kept as an option or dropped is the owner's decision; this worklog adopts nothing and authorises no
  successor.
- Reproduce: revision b03ccb4e plus the two harness files of Amendment 1 in the results commit;
  `bash experiments/coflo141a/run_all.sh results/coflo141a/primary evaluation/141A` (the car-shell arms U, Um, Cm with
  `run_objects.py objects --objects car_shell --lean`). Seeds, budgets and thresholds: section 5. Step log and exit
  codes: `results/coflo141a/primary/status`.
- Reviewer package: `evaluation/141A/index.html`, `index.pdf` (one figure per page), 20 figures, `summary.json`,
  `manifest.json` (sha256 of every file and of the raw sources). Raw output stays in `results/coflo141a/primary`
  (not tracked).

## 14. Addendum 2026-12-24: owner decision on the chart rule (provisional), after the results above

Sections 0 to 13 are unchanged and describe the rule of revision b03ccb4e. This addendum records a later owner decision;
it is not a confirmatory run and changes no verdict.

- Decision. The owner objected to the ragged chart lines on the cushion (islands on the faces, a fin-shaped spur at the
  rim) and, after an unnumbered probe with images, provisionally adopted the variant "normals averaged" for the atlas.
  The atlas itself stays an option of the mesh carrier; the owner did not decide on making it the default.
- Rule. (1) `zone_fraction` 0.05 -> 2.0: a flat or curved zone below two patch areas is taken into the zone around it.
  (2) New option `class_smooth` = 0.1: the normal class of a triangle is that of the normal averaged over the sheet
  (Gaussian, standard deviation 0.1 patch size). The 75 degree tilt limit and the projection use the normals themselves.
- Width. The owner chose the variant, not the width; the agent set 0.1. On the cushion it gave the lowest edge step, the
  fewest patches and no patch below 5 %. 0.25 gives a straighter line, with 1.04 / 0.76 % on the cushion and 1.50 % on
  the sofa. Both values were chosen after looking at results.
- Previous rule: `AtlasOptions(zone_fraction=0.05, class_smooth=0.0)`, equal to 8fbea065 in every returned array on
  cushion, sofa, car shell and lat-long sphere. The WL141A and WL142B harnesses use the default options, so their
  recorded numbers need their recorded revisions or these options.

Edge step (rms) of the known field, assembled readout R; one seed (the interior error, not listed, used 4,000 samples):

| object, patch size | patches | below 5 % | field A | field B |
|---|---|---|---|---|
| cushion, 0.125 | 75 -> 64 | 2 -> 0 | 1.44 -> 0.94 % | 0.95 -> 0.69 % |
| sofa, 0.25 | 392 -> 382 | 14 -> 18 | 1.38 -> 1.58 % | not measured |
| car shell, 0.25 | 1307 -> 1257 | 362 -> 418 | 2.12 -> 2.17 % | not measured |
| icosphere, 0.25 | 72 -> 72 | 0 -> 0 | 0.362 -> 0.364 % | 0.343 -> 0.346 % |
| lat-long sphere, 0.25 | 64 -> 64 | 0 -> 0 | 0.323 -> 0.323 % | 0.403 -> 0.403 % |

Whole scenes at patch 0.25 (partition only): LR3, 24 meshes, 4,042 -> 3,965 patches, 285 -> 279 below 5 %; BMW27, 141
meshes, 15,592 -> 15,151 patches, 2,974 -> 3,155 below 5 %. Patch area equals mesh area to 1e-12 on every mesh. Build
time of a cushion at that size 1.3 -> about 4 s (timed with other jobs running).

- Contract checks with the settings of section 5 pass on cushion and sofa: round trip 1.0, area ratio error at most
  1.3e-13, chi2 per degree of freedom 1.002 and 1.004 inside the bounds, rigid edits and rebuild with identical
  addresses, no group across surfaces or sides. Playground self-check on the atlas cushion room: 0 differing ids and
  patches. Tests: test_coflo_atlas (21, two new), carrier_contract, records, playground, mesh_carrier, surfaces, readout.
- Limits. The rule helps the cushion and makes the edge step of the sofa and the car shell slightly worse. It acts on
  wrinkles much finer than a patch: on a synthetic bowl the line became 59 % shorter for wrinkles of 0.28 patch length
  and 7 % shorter for 0.63. Chart lines still follow triangle edges, so a fine sawtooth stays. No transport was run or
  rendered with the new rule, and the sections 8 to 10 results were not repeated.
- Raw output and images: `results/coflo_playground/cushion_views/adopted_rule` and `zone_rule_probe` (not tracked).

## 15. Addendum 2026-12-24: triangles split along the chart lines (provisional owner decision)

Follows section 14; not a confirmatory run, and no verdict above changes.

- Decision. After a prototype on the cushion, the sofa and the other LR3 objects, the owner provisionally adopted
  splitting the triangles along the chart lines, and left a small island on the bottom of Vase_0002 as it is. The atlas
  stays an option of the mesh carrier.
- Rule (coflo/geometry/lines.py, options in atlas.py). The flat / curved decision (`line_smooth` = 0.05 patch sizes) and
  the normals behind the class (0.1) are averaged over the surface by heat flow, and triangles are split along the level
  lines. Not split: edges longer than one patch size (`line_edge`), smooth pieces below one patch area (`line_piece`).
  A part below 0.05 patch area that the tilt limit cut off joins a neighbour it fits (`fragment`). The renderer keeps
  the given mesh; triangle indices outside the chart are those of the given mesh.
- Tilt limit. With this rule the 75 degree limit also holds against the axis a chart is projected along. Before, only
  the mean normal was tested (largest tilt on LR3 and BMW27 77.4 degrees; now 75.0).
- Previous rule: `AtlasOptions(line_smooth=0)`, equal to d5418647 in every returned array on the 24 LR3 meshes.
- The agent chose the widths and limits, after looking at results.

Whole scenes at patch 0.25 (partition only; area preserved to 1e-12): LR3, 24 meshes, 3,965 -> 3,969 patches, 279 -> 280
below 5 %, class and zone line length 232 -> 215; BMW27, 141 meshes, 15,151 -> 15,155 patches, 3,155 -> 3,094 below 5 %,
length 1,086 -> 830. Build time, timed next to other jobs: sofa 1.5 -> 3.6 s, car shell 1.3 -> 5 s.

Edge step (rms) of the known field, assembled readout R, one seed:

| object, patch size | patches | field A | field B |
|---|---|---|---|
| cushion, 0.125 | 64 -> 69 | 0.94 -> 0.95 % | 0.69 -> 0.73 % |
| sofa (Sofa_0001), 0.25 | 382 -> 378 | 1.58 -> 1.34 % | 0.98 -> 0.89 % |
| Sofa_0002, 0.25 | 160 -> 163 | 1.56 -> 1.41 % | 1.03 -> 0.95 % |
| Sofa_0003, 0.25 | 144 -> 145 | 2.34 -> 2.23 % | 1.74 -> 1.56 % |
| Vase_0001, 0.25 | 18 -> 20 | 9.89 -> 6.12 % | 6.71 -> 6.02 % |
| Vase_0002, 0.25 | 7 -> 6 | 17.24 -> 14.93 % | 14.65 -> 9.55 % |
| Vase_0003, 0.25 | 6 -> 6 | 13.82 -> 8.20 % | 12.21 -> 9.02 % |
| Vase_0004, 0.25 | 18 -> 18 | 7.60 -> 6.46 % | 6.33 -> 7.00 % |
| WhitePaint_0005, 0.25 | 46 -> 46 | 4.92 -> 5.18 % | 4.02 -> 4.23 % |
| Cushions_0001, 0.25 | 16 -> 17 | 4.88 -> 6.79 % | 2.54 -> 2.80 % |

Cushion room of E5 (same budgets, seeds and references; two state seeds), orders 3 to 8 against the path-traced
reference, relative rmse in percent; the two seeds differ by 0.1 to 0.35:

| arm | patches | cushion | cube | rest |
|---|---|---|---|---|
| grid partition (C of E5) | 322 | 1.17 | 1.60 | 1.19 |
| atlas, WL141A rule (U of E5) | 291 | 1.19 | 1.64 | 1.21 |
| atlas, lines on triangle edges | 280 | 1.32 | 1.74 | 1.24 |
| atlas, triangles split | 285 | 1.07 | 1.40 | 1.18 |

Read as no measurable loss, not as a gain. The flux per order agrees to 0.013 %.

- Contract checks with the settings of section 5 pass on cushion and sofa (round trip, area, chi2, rigid edits and
  rebuild with identical addresses, no group across surfaces or sides). Playground self-check on the atlas cushion room:
  0 differing ids and patches. Tests: atlas (28), carrier_contract, records, playground, mesh_carrier, surfaces.
- Limits. Cushions_0001 at 0.25 has a clearly larger edge step on field A, WhitePaint_0005 slightly larger ones; causes
  not examined. Objects made of loose small parts gain patches (BMW27 tyres, 151 -> 208 in an earlier state of the
  rule). The sofa room and the edge step of the car shell were not run with this rule: stopped to close the work.
- Raw output and images: `results/coflo_playground/cut_lines/integrated` and `rooms` (not tracked).
