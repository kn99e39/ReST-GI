# Geometry-driven Relation Architecture (WL131 candidate design; not adopted)

Status: candidate design of the owner-authorised regular batch WL131 (brief "Geometry-driven Relation Discovery and
Relation-local Adaptive Quadrature", 2026-12-14). It is evaluated by protocol `gr131_v1`
(`experiments/ecro_gr131/protocol/gr131.json`); its results and verdicts live only in
`docs/worklogs/131_WORKLOG_*.md`. Nothing here is adopted, and nothing here authorises a successor.

## 1. Scope and ownership

- **Owned by this design (main session):** carrier use, discovery hierarchy, relation discovery, visibility semantics of
  the relation rays, quadrature, relation storage, cache validity.
- **Not owned (H2 / dielectric session):** functional state, sender / receiver functionals, optics, readout. The H2
  architecture, its generator and OWN ownership are not changed.
- **Shared contract (Functional Coupling Interface).** A coupling is a list of relation rays per receiver patch. Each ray
  carries:
  - the receiver endpoint (u, v, z, φ) and receiver bin;
  - a quadrature weight in the native measure;
  - at a hit, the sender patch, sender bin and sender endpoint (u, v, z, φ).

  The frozen WL126D consumer (`render126d.Coupling`) reads exactly this, and so does the WL126 coverage decomposition
  (`couple126` ray dict). WL131 supplies different rays and weights, never a different format.
- **Unchanged:**
  - the persistent transport patches (B1-Q on the WL129 cases; the WL86 world grid on the WL126 fixtures);
  - the 64 equal-solid-angle bins in the patch frame, with their addressing;
  - the relation statement (origin offset, validity test, hit → (patch, bin), B1-Q CSA, WL86 front test);
  - the budget of 512 relation rays per receiver patch.

  No adaptive partition, support, bin or patch change is made.

## 2. Identities (C1, C9)

| identity | definition | persistence |
|---|---|---|
| transport patch | carrier id (B1-Q / WL86) | carrier contract (WL129A) |
| hierarchy node | (object, node index) of a per-object binary BVH | topology built once from the canonical (object-frame / T0) patch centroids; bounds refit per pose; ids never change under rigid edits |
| relation record | (receiver patch, node) | recomputed only when its receiver or its node's object changes pose (§5) |
| sample | (receiver patch, pass, bin or technique node, stratum j) | its random numbers are a counter hash of (seed, sample id, dimension); an unchanged id gives the same ray at any pose and in any batch order |

Hierarchy nodes are search indices, not transport units: they never own radiance and never replace a patch (Architecture
§3a, the search-index rule recorded in `FNTO_ARCHITECTURE_CONTRACT_V0_1.md` and `RESEARCH_CENTRIC_TOPIC.md`). Storage
layouts (Bq / E1 tables, Local441 stencils) are untouched; a record is independent of them (C9).

## 3. Discovery (R3 mechanism; C2, C6)

**Proxies.** Each patch carries:
- the posed AABB and bounding sphere (exact from piece triangles on B1-Q and from rectangle corners on WL86; WL86 sphere
  patches use a 9 × 9 map grid with a 1 % radius margin);
- an oriented normal cone;
- the receiver support `inf_{x∈p} x·n_p`.

All spheres are padded by 2·10⁻⁴ m for the 10⁻⁴ m origin offset.

**Traversal.** Per receiver patch, every object's BVH is traversed level-synchronously on the GPU with two exact
conservative culls:
- **plane:** `sup_{y∈AABB(node)} y·n_p ≤ inf_{x∈p} x·n_p`. No relation ray of p (z ≥ 0 in the patch frame) can reach the
  node.
- **facing:** `angle(a_node, u) − β_node − δ ≥ π/2`, where u is the axis and δ the half-angle of the direction cone from the
  node sphere to the receiver sphere. Every node surface faces away from every point of p, and the relation statement
  rejects back hits (WL86 front test; B1 one-sided pieces and the KFRONT / KBACK side split).

There is no visibility test (potential connectivity is not visibility), no distance cut and no size cut.

**Cap.** A predeclared per-receiver record cap M (1,024) bounds memory. Inside a level, nodes with larger bound solid angle
are expanded first. Internal nodes that cannot be expanded become *unresolved node records*: they are conservative, counted
and never dropped. Records are never materialised for all pairs. Visited pairs, culls by reason, leaves, unresolved
records, records at cap, time and peak memory are reported.

**Footprint.** For record r = (p, node), the conservative direction cone is
`axis = c_node − c_p`, `half-angle = asin((r_p + r_node)/d)`, and the full hemisphere when the spheres intersect. In p's
frame it is bounded by a rectangle `[z0, z1] × [φ0, φ0 + Δφ]` in the bin parameters.

**Completeness.** Every relation hit must lie in a record's subtree with its direction inside that record's footprint.
"Uncontrolled missing support" is a stop condition.

## 4. Quadrature

All arms estimate the same quantity: the receiver patch-mean of `∫_bin L_in(x, ω) cos θ dω`. Every arm samples x
uniformly over the patch (stratified) and ω in solid-angle measure. A ray's weight is `cos θ / (density of ω)`. With 8
uniform rays per bin this is the native `z·dΩ/8`. No Jacobian change is needed (C4).

**R3 (simple, geometry-only allocation).**
- For each receiver p and bin b, the key density is `c_{p,b} = Σ_r k_r ρ_{r,b}`, where k_r is the number of patches under
  the record and ρ_{r,b} the fraction of r's footprint solid angle inside bin b.
- Allocation: `n_{p,b} = 1 + LR(512 − 64, c_{p,b})` (largest remainder; uniform if c ≡ const).
- Bin b is cut into n_b equal-solid-angle cells (rows in z of height ∝ their cell count) and the patch into n_b equal-area
  cells.
- Angular cell j is paired with spatial cell π(j), where π is a hashed permutation per (p, b). One jittered ray per cell,
  weight `z·dΩ_b/n_b`.
- The estimator is unbiased (stratified sampling of a fixed, geometry-only partition). Every bin keeps at least one ray.

**R4 (relation-local, adaptive; conditional on R3 passing its contracts).** Two passes, 256 rays each, with fixed weights
½.
- **Pass 1** is R3 at 256 rays. It is the pilot and is kept in the estimator.
- **Pass 2** is a multi-sample mixture with the balance heuristic, which is unbiased for the hemisphere integral of
  cos·L:
  - a defensive per-bin technique holding max(half of pass 2, 64) rays, allocated over the bins by the R3 rule
    (`n_def = 1 + LR(·, c_{p,b})`, at least 1 per bin), uniform inside each bin;
  - relation-local techniques holding the rest of pass 2. Each samples ω uniformly inside one record's footprint
    rectangle. The ray's bin is the bin its direction falls in. A receiver without enough techniques gives the unused
    rays to the defensive part.
  - At 512 rays this is 128 defensive + 128 relation-local rays. At 256 it is 64 + 64. At 128 pass 2 is entirely
    defensive, so R4 equals a two-pass R3.
  - *Design change after the dev smoke (disclosed).* The first dev version gave the defensive technique only one ray per
    bin. In the H1 B1 dev smoke this doubled R4's error over R3 (0.19 vs 0.09, physical field, 2 dev seeds). The change
    above, the standard defensive mixture (Hesterberg 1995), was made before any primary evidence. The primary run uses
    seeds and evaluation receivers disjoint from the dev ones.
- **Technique selection** uses only pass-1 geometry: hit identity and hit distance, both source-independent (C5):
  - Candidates are records whose footprint is smaller than one bin.
  - Score = k_r × {observed by a pass-1 hit: 1; unobserved: 2; refuted: ¼}. A record is refuted when it is unobserved and
    at least 2 pass-1 rays inside its footprint all stop nearer than `d − r_p − r_node`.
  - The top T = 64 records by score (ties broken by canonical node id) get rays apportioned by score (largest
    remainder).
- Pass 2 is conditionally unbiased given pass 1. The fixed-weight average ½(pass 1 + pass 2) is therefore unbiased.
  Low-importance directions keep the defensive density and the pass-1 floor. All 512 rays (pilot included) count against
  the budget.

## 5. Lifecycle under rigid edits (C8)

Given a mover set (objects whose pose changes), the selective update reads only the stored state and the poses. It never
reads a full rebuild.
1. **Records.** Discovery is visibility-free, so records between two static objects never change.
   - A receiver on a mover gets a full rediscovery.
   - Every other receiver is re-traversed only for mover roots.
   - A receiver whose mover relation set changes, or that touched a mover root at T_prev or T_cur, is fully rediscovered,
     because the cap and the best-first order may depend on it.
   - This covers new relation discovery: newly visible support is a record by construction.
2. **Allocation.** Recomputed for every rediscovered receiver (key density and counts). The others keep their counts and
   therefore their sample ids. A receiver whose counts changed regenerates its rays. A regenerated ray with the same
   canonical id and the same offsets as a stored ray is a stored ray.
3. **Rays.** A stored ray keeps its stored trace unless the WL129A legitimate rule invalidates it:
   - its origin patch is on a mover; or
   - its stored hit is on a mover; or
   - its stored segment (origin → hit, or → t = 30 on a miss) meets the previous or current mover box padded by 1 mm; or
   - its stored record carries the CSA residual flag.

   Every other ray (invalidated or newly generated) is retraced.

   For R4, pass-2 techniques are recomputed for every rediscovered receiver and every receiver with a retraced pass-1 ray.
   Their regenerated pass-2 rays follow the same rule.
4. **Shared carrier update.** The poses and the B1-Q coincidence tables (full detection at the new pose) are carrier
   geometry, not relation state. The selective update and the fresh rebuild share them.
5. **Determinism.** The key density is summed per receiver in record order (no atomic accumulation), so a receiver's
   allocation does not depend on which receivers are recomputed.
6. **Verification.** Selective state = fresh rebuild at the same pose, record for record, using the same canonical sample
   ids.

No approximate stale reuse. A full invalidation is reported as such, not as success.

## 6. Contracts

| contract | realisation | checked by |
|---|---|---|
| C1 identity | §2 | identities stable across poses; return to T0 bitwise |
| C2 discovery ≠ addressing | bins / patches untouched; records only choose rays | relation_q with native offsets = state_rays_q record for record |
| C3 joint endpoint | ray carries receiver and sender endpoints (bank format) | WL126D Coupling built from the bank |
| C4 measure | §4 weights; same measure for all arms | synthetic-field unbiasedness test; weight sum ≈ π |
| C5 linearity / source independence | discovery and allocation read only geometry and hit identities | synthetic superposition test; code audit |
| C6 visibility | relation statement unchanged; culls conservative | completeness test (§3) |
| C7 one flight | single-flight incident field; LOW / HIGH ownership unchanged | consumer unchanged |
| C8 dynamic validity | §5 | selective = fresh rebuild |
| C9 representation independence | §2 | records independent of E1 / Bq / Local441 |
| C10 distributed functional vs pointwise | WL126D Coupling (Pm / P1 projections) vs pointwise E1 / readout | H2 substitution table rows |

## 7. Known limits of the design (before evidence)

- Visibility-free records in closed rooms cover most pairs. In the H1 and WL86 dev smokes, records were about 75 % of all
  pairs: discovery bounds what is possible, not what is visible.
- The footprint includes receiver parallax: a 25 cm patch's footprint is wider than the sender's apparent size.
- Allocation is by key density, not by radiance. Source-weighted importance is deliberately excluded (C5).
- R4's adaptation uses only pass-1 identities and distances. It does not see radiance.

## 8. Amendment 1 (2026-12-14): piece-owned canonical address (B1-QP)

Added after the frozen C6 gate stopped the primary run. The sections above are unchanged; the full record is
`experiments/ecro_gr131/protocol/gr131_amendment1.json`.

- **What failed.** C6 on LR3: 69 native hit rays were outside every discovery record. The original failure is kept as
  evidence.
- **Cause.** The fault is in the B1-Q native relation that WL131 consumes, not in discovery. On a coincident-surface tie,
  B1-Q looks up the canonical address at the reconstructed end point `o + w t_c` (float32). The lookup uses 25 cm cells
  of that point.
  - In LR3, a canonical surface lies exactly on a cell boundary (z = 0). The reconstructed point falls 3e-8 m below it,
    in the neighbouring cell.
  - That cell holds another surface of the same object and face class, 1.7–18 cm lower. B1-Q addresses that surface's
    patch, which contains neither the primitive nor the end point.
  - The historical path is unaffected, because the renderer's hit point lies exactly on the plane.
- **Extent.** A whole-bank ownership audit found 599 failing canonical addresses at T0, all in LR3. BMW27, R1 and the
  synthetic cases have none. 69 of the 599 are the C6 failures; the other 530 are wrong but happen to be covered by a
  discovery record.
- **Correction.** A canonical address is now the patch that owns the B1 piece containing the canonical end point. That
  piece is cut from the canonical primitive, on the canonical side, and is the nearest by float64 point-triangle
  distance; equal distances resolve to the smaller patch id. This is the ownership that the cell hash approximates.
  - Nothing else changes: the historical address, the canonical choice, `t_c`, side, flags, bins and every
    non-canonical record.
  - It is implemented as the isolated subclass `b1qp131.CtxQP`. `b1q129a` and the WL129A results are unchanged.
- **Unchanged.** C6 and every other criterion, the discovery and quadrature mechanisms, the budgets and the seeds. The
  B1-Q stages are rerun into a new run root.

### 8.1 Amendment 1, item 2 (2026-12-14): persistent relation state of the lifecycle

- **Finding.** The B1-QP qualification found lifecycle (C8) mismatches between the selective state and the fresh rebuild
  in LR3 and BMW27. They are identical under the unchanged B1-Q, so the address correction did not cause them. They sit in
  two fields only; hit, t, segment, records and counts are equal.
  - **Miss-ray bin.** B1-Q bins every ray in the frame of patch `max(hit, 0)`, so a ray without a patch hit is binned in
    patch 0's frame. In LR3 patch 0 belongs to the vase, so after a vase rotation the stored value of every miss differs
    from a fresh one. No consumer reads a bin where hit < 0.
  - **Flags bit 1** ("canonical primitive differs from the reported one"). Among coincident triangles, the reported
    primitive changes when the scene BVH is rebuilt for a new pose, even far from the mover. The canonical hit, t and end
    point do not change. Only the CSA statistics and the C2 raw-statement check read this bit.
- **Change (owner-approved).** The persistent ray trace holds only defined fields:
  - hit;
  - the bin, with the sentinel 255 where hit < 0;
  - t;
  - flags bits 0 (coincident), 2 (residual, used by invalidation) and 3 (tie);
  - the segment.

  The raw bin and bit 1 are kept per ray as diagnostic fields. They are reported separately and are not part of C8
  equality.
- **Unchanged.** Bitwise equality of every persistent field, the relation statements, C2, CSA, E1, R4, the invalidation
  rule and every hypothesis and mapping. The raw mismatch records are kept as historical evidence.
