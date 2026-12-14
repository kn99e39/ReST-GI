# Adaptive spatial carrier: design and contracts (WL129)

Status: **tested in WL129 (closed 2026-12-13); not adopted.** Frozen verdicts: APF-H1 CONTRACT_FAILED, APF-H2 CONTRACT_FAILED, APF-H3 NOT_SUPPORTED. Batch record: `docs/worklogs/129_WORKLOG_ADAPTIVE_PATCH_FITTING.md`.
Protocol: `experiments/ecro_apf129/protocol/apf129.json`. Code: `experiments/ecro_apf129/`.

This document defines the spatial carrier arms compared in WL129 and the contracts C1–C7 each arm must meet. It does not
introduce a generator, a learned operator, an H1/H2 implementation, dielectric transport, incremental global state,
selective production invalidation, dynamic repartitioning or non-rigid support.

## 1. What a spatial carrier is

A spatial carrier is the surface partition on which the ECRO state lives: a set of patches p = 1 … N_P. Each patch has:

- its support: a set of triangle pieces of one object;
- its side (front, or back for two-sided open meshes);
- a frame (n, t, b) and area;
- 64 angular bins of outgoing radiance (the frozen ECRO bin layout: 4 rings uniform in cos θ × 16 sectors).

Three things depend on the partition:

- the relation, i.e. K = 512 rays per patch (κ = 8 per bin) cast from area-uniform points of the support;
- the lookup that maps a ray hit to (patch, bin);
- the readout of a query point from its receiver patch.

The angular layout, the ray budget and every downstream operator are held fixed. Only the spatial partition and, for
R-Control, the placement of the relation rays vary.

## 2. Arms

| Arm | Support | Frame | Under a rigid edit |
|---|---|---|---|
| **B0** historical world grid (`mesh102.MeshGeom`) | (object, 6-way dominant-normal class, world 25 cm cell); triangles clipped at cell planes | world | the moved object is re-partitioned in world cells; patch count and later ids can change |
| **B1** persistent carrier control | the B0 partition of the T0 geometry, held in the object frame | object | pieces, ids and areas are kept; frames are moved by the pose |
| **A1** adaptive object-local partition | §3; fitted once at T0 at exactly the B1 patch count | object | as B1 |
| **R-Control** relation placement | the B1 support unchanged | object | as B1 |

R-Control changes only where the 512 relation rays of a patch start and point:

- `iid`: independent offsets per patch;
- `S`: spatially stratified;
- `A`: stratified in angle within a bin;
- `SA`: stratified in both, with the spatial strata randomly permuted against the angular strata.

Every R-Control variant uses the native ray count.

## 3. A1 rule

Construction is per object and top-down. It is a greedy binary partition that maximises error reduction, run until the
total patch count (patches = leaves × sides) equals the B1 count exactly.

**Error of a region R.** Area-uniform samples s carry an area a_s, a position x_s, a face normal n_s and a weight w_s. Then

e(R) = Σ a_s w_s |x_s − x̄_w|² + μ Σ a_s |n_s − n̄_a|²,

with w_s = Σ_sides clip(ℓ_side(x_s), ℓ_min, ℓ_max)^(−p).

**Samples (tessellation-independent lattice).** Each triangle is assigned to its dominant normal axis k. That class is sampled
where lines parallel to k cross it, the lines passing through a jittered lattice that is fixed in the object frame:

- the spacing h_o is set from the object's area and its share of the 256·N sample budget;
- the jitter is a hash of the lattice index;
- a sample's area weight is h_o² / |n_k|.

The sample set therefore depends only on the physical surface. Samples are kept in a canonical order (object, axis, lattice
index, depth), so the per-sample coupling rays do not depend on the triangulation either. Near-ties are resolved
deterministically: between candidate split directions, and between heap gains, at a relative margin of 1e-9.

This replaced an area-CDF stratified sampler before the freeze. With the CDF sampler the partition of the same plane depended
on its triangulation (best-match IoU 0.77). The development calibration was rerun with the lattice sampler.

**Coupling length.** ℓ_side(x) is the harmonic mean of the hit distances of 32 cosine-distributed rays leaving x on that
side. It is computed once on the T0 geometry. ℓ is a geometric quantity that is independent of radiance: allocation never
reads the lighting, a field or a reference.

**Candidate splits:**

- planes orthogonal to the 3 object axes and to the weighted principal axis. The plane is placed at the SSE-optimal
  position, inside a gap between sample projections, and not within 10 µm of the plane of a parallel triangle;
- one normal-space split n·v ≥ c along the principal axis of the normal covariance, with c inside a gap of the triangle
  normal projections.

A spatial split clips triangles exactly into fan pieces. A normal split moves whole triangles.

**Admissibility (cone constraint).** Every triangle normal of a leaf must lie within 54.7356° of the leaf's area-weighted
normal. That is arccos(1/√3), the half-angle bound of B0's dominant-axis class. A leaf that violates the bound is split in
normal space before any error-driven split. Without this constraint the fitted partition merged opposite faces of thin
boxes (mean cosine to the patch normal ≈ 0 for 1 % of the patches in the development fixtures).

**Lookup.** A triangle that lies wholly in one leaf maps directly (TRI_GROUP). A triangle split across leaves is located
by traversing the object's tree with the hit point and the face normal, both in the object frame. G2P then maps the leaf
to its front or back patch.

**Parameters.** The parameters are fixed in the frozen protocol. Development calibration of (p, ℓ_min) was confined to the
designated development fixtures D1 / D2. The selection rule was fixed before that sweep ran.

## 4. Contracts

| Contract | Statement | How WL129 checks it |
|---|---|---|
| **C1 surface-owned support** | Every piece of the surface belongs to exactly one patch per side. A patch has one object, one material and one side. Coverage is complete. Connectivity is reported. | Per-triangle piece-area sums against triangle areas; per-object area totals; a piece-interior lookup round trip (CPU and GPU); a per-patch object / side check; connected components per patch |
| **C2 persistent identity** | Under a rigid edit of an object, its patches keep their identity (id, pieces in the object frame, area, side, material) and their frames move with the pose. **Persistent identity is not factor validity**: the relation and any state attached to a moved or occluded patch must still be invalidated. | Per-edit table identity against T0; frame transport error; ids of every other object unchanged; return-to-initial |
| **C3 tessellation independence** | The partition of a physical surface should not depend on how that surface is triangulated. | Tessellation families (plane, material boundary, piecewise-planar fold) at several levels and patterns: matched-patch IoU on the physical surface; patch-count and Module E variation |
| **C4 measure preservation** | Piece areas sum to the mesh area per object and per triangle. Area-uniform sampling of a patch is uniform over its support. | Area identities (relative tolerance 1e-6); sampling uniformity checks in the CPU tests |
| **C5 resource accounting** | N_P, N_R (rays) and N_F (state floats = N_P × 64 × 3) are equal across arms. Partition metadata is counted separately. | Exact patch counts; native κ; metadata bytes (B0 keys / cell tables vs the A1 tree) |
| **C6 H2-compatible interface** | A relation record is r = (i, x_i, ω_i, j, x_j, ω_j, w_r): sender patch and point, direction, receiver patch and point, weight. The record is identical in form for every arm. No H2 operator is implemented. | Relation export of the same record layout for B0 / B1 / A1 |
| **C7 coverage vs validity** | A rigid mover can invalidate stationary–stationary relations (occlusion and disocclusion). An update must use conservative invalidation or a full rebuild. Identity persistence does not license reuse. | Per edit: the relation is rebuilt fresh; changed records are counted by class (mover endpoint / stationary–stationary); the conservative swept-volume invalidation set must contain every changed record |

## 5. Evaluation modules (summary; the protocol is authoritative)

- **E: common-domain coupling operator.** Single-flight E1 at area-uniform query points, read out in the query frame
  (64 bins). It is compared with a path-traced reference of the same field, under common random numbers. The total error
  splits exactly into:
  - relation error (native minus dense relation);
  - readout / integration error (dense minus the projected reference);
  - projection error (projected minus the true reference).

  Fields: uniform diffuse, spatial spot, directional lobe, and the physical first-bounce field (Balance MIS for area
  lights, NEE only for delta lights).
- **F: physical oracle transport.** WL118J MIS tables built on each carrier with the frozen seeds. They are read out
  through the frozen WL118K camera pipeline and compared with the qualified partition-independent references (BMW27 smooth
  opaque, LR3 opaque). The frozen protocol ran Module F on BMW27 only; LR3 Module F was NOT_RUN, because no qualified LR3 MIS
  camera pipeline exists.
- **G: rigid-edit persistence and coupling correctness.** Edit sequences (grid-crossing translations, rotations,
  reversal, near contact, occlusion, stationary-endpoint visibility, consecutive edits) against a fresh rebuild.
- **H: tessellation robustness** (C3).
- **Economics:** construction, lookup, memory and update / rebuild costs. They are reported only as measured; there is
  no runtime claim beyond that.

## 6. WL129A addendum: B1-Q qualification candidate (2026-12-14)

WL129A (a suffix batch of WL129) closes the numerical-correctness and dynamic-validity questions that WL129 left open for the
B1 persistent carrier. It adds no new partition and changes no support, patch count, bin layout or ray budget. Protocol:
`experiments/ecro_cq129a/protocol/cq129a.json`. Code: `experiments/ecro_cq129a/`. Batch record:
`docs/worklogs/129A_WORKLOG_PERSISTENT_CARRIER_QUALIFICATION.md`. This section records the candidate's design. The results
are in the worklog.

**Arms.**
- B1-Historical is unchanged.
- B1-Q is an isolated candidate derived from B1.
- B0 is the identity control only.
- A1 stays archived.

**Where B1-Q differs from B1.** The tables, the piece-to-patch lookup and the relation statement are bitwise B1. The only
change is coincident-surface canonical addressing (CSA) of the receiver:
- **Coincidence tables.** These are pairs of triangles that are coplanar within DELTA = 2 ulp32(scene diagonal) and overlap
  with positive area, whatever their orientation or object. They are detected per pose on the renderer's float32 vertices.
  Under an edit the tables are updated incrementally: the static pairs plus a detection focused on the mover's triangles.
- **Candidates.** If the reported primitive has partners, the candidates are the members of its connected component in the
  partner graph whose triangle contains the ray's plane intersection within EPS_X = DELTA. This is a float64 edge-line test.
  Partnership is not transitive, so the component makes the candidate set independent of which member the tracer reports.
- **Canonical primitive.** It is the candidate with the smallest key: the global triangle id, plus 2^31 if the candidate's
  geometric normal does not face the ray. A ray meets the side of a surface that faces it, so of two back-to-back coincident
  triangles the facing one is kept. The canonical primitive is used only for a tie (two or more candidates) or a residual (the
  reported primitive fails its own test). The receiver address is the B1 lookup of the
  canonical primitive at its plane distance; the side comes from its geometric normal. Every other record keeps the
  historical address and end point bit for bit.
- **Residual flag.** A residual record is flagged. The flag is persistent state, and the invalidation rule treats a flagged
  record as invalid at every update.

**Record definition.** A record is (receiver patch, bin on a hit record, segment). The bin of a non-hit record is not part of
the relation; WL129 computes it from patch 0's frame.

**Legit invalidation rule.** The rule uses only the stored state and the mover poses. A record is invalid if any of the
following holds:
- its sender is on a mover;
- its stored receiver is on a mover;
- its stored segment meets the previous or the current mover box, padded by 1 mm;
- its stored record is flagged residual.

This replaces, for any validity claim, the WL129 frozen rule. That rule also read the full rebuild's receiver and segment.

## 7. WL129A outcome (2026-12-14)

The candidate in §6 was evaluated under the frozen protocol `cq129a_v1` and is not changed by this record. All seven WL129A items are SUPPORTED. The original WL129 C1 round trip and the posed barycentric test still fail as written; the replacement criteria are recorded separately. B1-Q is qualified as a spatial research baseline, and selective validity is qualified separately. Production adoption is pending. Measurements, limits and open questions: [WL129A worklog](../worklogs/129A_WORKLOG_PERSISTENT_CARRIER_QUALIFICATION.md).
