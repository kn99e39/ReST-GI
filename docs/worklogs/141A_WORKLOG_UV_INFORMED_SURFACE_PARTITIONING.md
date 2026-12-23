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
