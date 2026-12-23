# WL142 (provisional number) — Relation validity under rigid edits: joint endpoint records and selective rebuild of the free-space coupling

Append-only record. Sections are added in order; earlier sections are not rewritten.

## 0. Start

- Date: 2026-12-24 (work began about 04:25 local time, during the last steps of the WL141A chain).
- Authority: owner message of 2026-12-24, about 04:15: after the WL141A chain, do not wait for review or approval; until
  11:00 decide by my own judgment the next step that the roadmap needs and carry it out; no questions, the owner is
  asleep. The roadmap meant is the "Pose-invariant carrier, relation and Global-factor reuse track" of
  `docs/RESEARCH_ROADMAP.md`. This go-ahead covers this morning's work only. It does not cover a push, adoption into the
  central documents, a server or a successor.
- Number: 142 is my proposal (last regular number 141; a new hypothesis, not a follow-up of the partition question of
  WL141 / WL141A). The owner decides the classification.
- Worktree `C:/Projects/ReST-GI_wt141`, branch `Canonical_CoFLO`. Development began on top of b03ccb4e (WL141A freeze
  commit); the freeze commit of this batch sits on e78afd85 (WL141A results).
- Machine: the local PC only (RTX 5080 16 GB, Windows 11), Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3 `cuda_ad_rgb`
  (the `.venv-cu128` environment of WL141 / WL141A). No server.
- Concurrent work: the WL141A chain (same worktree, same GPU) finishes first; the WL140 session works in the main tree
  and on LabServer69. This batch edits no file of WL140 (`coflo/transport/layout.py`, `scene_state.py`, `compose.py`,
  `coupling.py` are untouched) and no file of the frozen WL141 / WL141A harnesses; it adds new files only.

## 1. Why this step, and its scope

The roadmap orders four gates: (1) persistent local patch partition, (2) relation validity and selective state update,
(3) Global-factor reuse, (4) end-to-end reuse validation. Gate 1 has two candidates awaiting the owner's review (WL141,
WL141A); neither is adopted. What gate 2 needs from gate 1 is already measured and does not depend on which partition is
chosen: a carrier whose addresses do not change under a rigid edit (WL141 V3; the analytic primitive carrier is
object-local by construction). So the first question of gate 2 can be asked now, on the committed carriers:

> Which geometry-dependent records of the canonical state build change under a rigid edit, can the unchanged ones be
> certified and kept, and does a state built from selectively updated records equal the same-architecture full rebuild at
> the edited state?

Scope of this batch:

- the explicit part of the canonical response (source projection, intrinsic response, free-space coupling, the explicit
  orders b_2 .. b_(D-1) that the camera's H buffer reads), on opaque surfaces, with the physical Lambert operator of the
  WL141 fixture;
- one new mechanism: joint endpoint records of the source projection and of the coupling, with a conservative validity
  rule (section 3);
- measurement of what is invalidated, why, and what it costs.

Not in scope, and not claimed: the learned Global generator and its factors (gate 3), learned response operators,
dielectric and medium domains (ray-level exits and boundary captures), edits of emitters, non-rigid edits, scene-scale
feasibility, runtime optimisation, adoption. The canonical coupling (`coflo.transport.coupling`, `compose`) is not changed;
the records are a candidate beside it.

## 2. What the canonical build depends on (read from the code at b03ccb4e)

| Stage | Code | Depends on | Under a rigid edit |
|---|---|---|---|
| Source projection s | `coupling.source_state` | emitter packets (seeded), geometry | a packet changes only if its ray meets an edited surface before or after the edit |
| Intrinsic response S | `operator.apply_response` | compiled operators per material group, spatial weights per patch; patch-local | none (the operators live in object-local addresses) |
| Coupling C b | `coupling.couple` | rays drawn from the outgoing state b in proportion to its flux, then geometry | every ray depends on the whole state b: the draw changes whenever b changes anywhere |
| Relation F (generator input) | `relations.form_factors` | rays fixed per patch in local addresses (seeded), geometry | a ray changes only if it leaves or meets an edited surface |
| Global generator | `generator.PatchGeometry`, `global_incident` | world position / frame of every patch, F, open fraction, a global mean at each round | every factor (gate 3, not examined here) |

The coupling is the stage without a reusable record. Its estimator is unbiased for C b, but its samples are a function
of b: after an edit the source state changes somewhere, so b_1 changes, so all rays of C b_1 are redrawn, including the
rays between two surfaces that did not move and whose mutual visibility did not change. This is invalidation by the
representation (the estimator), on top of the physically necessary one. A selective update of the coupling is not
defined for it: there is no term to keep.

## 3. Mechanism: joint endpoint records (`coflo/transport/records.py`)

A record is one ray of a coupling estimator whose two dependencies are separated:

- **Sender endpoint**: an address (patch, direction bin, q) of the carrier, fixed once by a counter-based random stream
  (a splitmix64 hash of the seed and the record index). Every patch holds the same number of records; they are shared
  among its direction bins in proportion to the bins' projected solid angle; q is uniform in lattice coordinates. Within
  one (patch, bin) the k-th record's q is `frac(shift + k * alpha)`: a rank-one sequence of low discrepancy in four
  dimensions (alpha: powers of the inverse of the real root of x^5 = x + 1) with a counter-drawn shift per (patch, bin).
  The sender endpoint is a function of the seed and the record index only: it does not depend on the pose or on the
  state. Any subset of records can be drawn again on its own.
- **Receiver endpoint**: the address (patch, bin, q) where the ray from the sender endpoint arrives on the front side of
  a carrier surface in the current geometry, or none. Stored with the surface that was hit and the hit distance, and with
  the revision at which the record was last traced.

Applied to an outgoing state b, the records give `(C b)(receiver) += p_b(sender) / n_b`, where `p_b` is the state's
lattice density at the sender endpoint and `n_b` the number of records of that (patch, bin). The canonical estimator
draws the same density by importance sampling; the records weight a uniform draw by it. Both have the expectation C b.
The measures are the lattice's own, so no area or solid-angle factor is introduced. The source projection is kept the
same way (`SourceRecords`): the emitter packets of `source_state`, with the same random streams, each with its receiver
endpoint and flux.

**Validity rule.** After a rigid edit of some carrier surfaces, a record can change only if

- A: its sender endpoint lies on an edited surface, or
- B: the surface it hit is an edited surface (this includes every ray an edited surface used to block), or
- C: the segment from its sender endpoint to its hit meets the bounding box of an edited surface at the new pose (padded
  by 1e-3; the box is the tracer's own box of the shape).

Argument: a ray from a sender that did not move is the same ray in the world. Its first hit can change only if the
surface it hit moved (B) or if a moved surface now lies between the sender and that hit (C is a superset of that). A
sender that moved has a new ray (A). Every other record is certified unchanged and kept; A, B and C are traced again in
the edited geometry. The rule is conservative: a traced record may turn out unchanged, which is counted.

**What stays per pose and what is recomputed.** The record tables are the geometry-dependent state: they are updated
selectively. The transport values (s, b_1, b_2, ...) are recomputed from the tables by applying them, which involves no
ray tracing and no address lookup. The intrinsic response is not touched by a rigid edit.

**Known properties and limits of the mechanism, before any measurement.**

- The same table is applied at every order, so the estimates of successive orders are correlated (the canonical coupling
  uses independent draws per order). Each application is unbiased for a given state; a path that uses the same record
  twice makes the product biased at order 1 / n. The fidelity check of section 4 (K4) is what tests this.
- The draw is uniform in the measure, not proportional to the flux. For states that are strongly non-uniform the
  variance at equal ray count is higher than the canonical one. Measured, not assumed.
- Memory: 27 bytes per coupling record, 39 bytes per source record.
- Not handled: outgoing states with domain exits kept as rays, ray-level boundary captures, edits of emitters or of
  shapes outside the carrier.

Development notes (before the protocol was fixed; none of these numbers is evidence):

- Focused tests `tests/test_coflo_records.py` (7 tests) on a small room with one sphere: the counter stream; source
  records reproduce `source_state` (relative L1 below 1e-5); the records' incident flux per surface agrees with the
  canonical `couple` within 3 %; a selective update equals the full rebuild record by record and returns to the rest
  table when the edit is undone; an edit that changes no pose traces nothing.
- Spread of q inside a (patch, bin), small test room, error of the incident state against an 8,192-per-address
  estimate (relative L2 over all lattice nodes, three seeds): independent draws 0.790 / 0.409 at 256 / 1,024 records per
  address, the shifted rank-one sequence 0.742 / 0.370. The sequence is the default; `sequence="independent"` remains.
- The carrier's identity hash differs between two rotations of the same analytic primitive (it hashes the stretch of the
  pose matrix, whose round-off depends on the rotation), although the addresses are the same. The records therefore check
  the address layout (bins; per surface: name, kind, patch size, patch count), not the hash.
- The WL141 fixture compiles its Lambert operator from unseeded draws of torch's global stream, so two fixtures differ in
  their compiled operator by sampling noise (about 0.65 % in a coarse probe). The harness seeds the stream before each
  compile, which makes the difference of two fixtures a test of pose dependence, and every edited pose uses the operators
  compiled at rest.

- Full-scale probe of the harness with development seeds (9001, 9002; `results/coflo142/dev`, not evidence). The first
  runs ended with an access violation: on Windows host and GPU allocations are both charged to the commit limit of the
  system (67.9 GB on this PC), the harness held three copies of both record tables and two sets of states on the host,
  and the process reached the 30 GB cap of its job object while other sessions' processes held about 40 GB. Changes
  made for this, none of which touches a number: host copies of tables and states are parked as read-only memory maps
  of files (`lib142.Park`; `snapshot(store=...)` in `records.py`), the edited fixtures are built one at a time, only
  the full tables of "both" outlive their edit, and the chain runs its GPU steps under `guard142.py` (job cap 24 GB,
  watchdog on host memory and on the commit left to the system). With these the process stays near 20 GB. The seconds
  reported for applying the tables exclude the parking. Budgets of section 4.2 were not changed after the probe.
- The control of K4 was changed after this probe, before the protocol was fixed. As first drafted, K4 compared the
  record states with the stored canonical units of WL141. On the development seeds that comparison held for arm P and
  failed for arm C on the sphere region (rest: records 1.560 % against stored canonical 1.356 %, bound 1.534 %; edit:
  1.092 % against 0.885 %, bound 1.032 %), with every flux order within 0.05 %. Followed up before deciding anything:
  (a) the incident flux of one coupling per receiver surface, records against canonical on one fixture: within
  -0.08 % .. +0.05 % on every surface; (b) the camera's H band of b_2 alone, same fixture: region means within 0.05 %;
  (c) one canonical explicit-order state built on this batch's fixture (seeded response, state seed 141001, arm C at
  rest): sphere RMSE 1.554 % and bias -1.453 % against the reference, the records 1.556 % and -1.453 %, their mutual
  difference on the sphere 0.026 % of the reference level; the stored unit of WL141 differs from that canonical state
  by 0.229 %; two stored units of different state seeds differ by 0.165 %, two such canonical states on this batch's
  fixture by 0.015 %. The stored units carry other instances of the compiled response, one per unit: WL141's fixture
  compiles it from unseeded draws. Comparing the records with them therefore
  mixes the coupling estimator with the response instance. Section 4 states the control accordingly (canonical states
  built on this batch's fixture); the comparison against the stored units is kept and reported beside it. The
  thresholds of K4 were not changed.

## 4. Primary protocol (declared before the confirmatory runs)

Harness: `experiments/coflo142/` (`lib142.py`, `run_edit.py`, `run_canonical.py`, `control142.py`, `run_regression.py`,
`analyze142.py`, `report142.py`, `guard142.py`, `run_all.sh`). The WL141 fixture and its analysis are imported unchanged from `experiments/coflo141`.

### 4.1 Fixture, arms and edits

Fixture: the transport fixture of WL141 (`scene141.py`): a closed diffuse room 3 x 3 x 2.4 with an area light, one sphere
(radius 0.5) and one cube (half edge 0.35); physical Lambert operator compiled once; depth 8, so the camera's H buffer
reads R = b_2 + ... + b_7. Wall patches 0.5.

| Arm | Carrier | Canonical control (this batch's fixture) | Stored canonical arm of WL141 with the same carrier | Readout of the fidelity criterion |
|---|---|---|---|---|
| P | analytic sphere (patch 0.27) and box (0.35) | KP | P0 | A (assembled) |
| C | mesh carrier of the WL141 candidate (sphere 0.25, cube 0.35), constructed at rest and moved by `set_pose` | KC | C | R |

Every state of this batch (record states and canonical controls) uses one compiled response per arm: compiled at rest
with the compile seed of section 4.2 and used at every pose.

The WL141A atlas is not an arm: no partition is adopted, and the question does not depend on the partition.

Edits, each applied to the rest pose (`lib142.POSES`):

| Edit | What moves |
|---|---|
| nudge | sphere translated by (0.10, 0.05, 0) |
| sphere_far | sphere to its pose of the WL141 edit (translation and rotation), cube at rest |
| cube_turn | cube rotated in place about z (0.5 rad at rest, 1.1 rad after) |
| both | both objects to the WL141 edit pose (the pose the WL141 controls and references exist for) |

Further sequences: every edit undone by a second selective update (return to rest); the chain rest → nudge →
sphere_far → both, each update starting from the previous tables; an edit that changes no pose.

### 4.2 Budgets and seeds (fixed here, not tuned on results)

- Coupling records: a mean of 1,024 per (patch, bin), that is 65,536 per patch, shared among the 64 bins as 256, 768,
  1,280, 1,792 per bin of the four zenith rings. One table is used at every order.
- Source records: 8 launches of 2^22 packets (33.6 million).
- Record seeds 142001 and 142002 (source stream = seed, coupling stream = seed + 7). Operator compile seed 142900.
- Canonical control (KP, KC): WL141's budget, 32 launches of 2^22 packets per stage, state seeds 141001 and 141002,
  WL141's unchanged state build and camera read (`scene141.unit`).
- Camera: 256 x 256, 256 samples per pixel, seed 141100; 4 passes for the units of K4, 1 pass for the edit images.
- References: path traced, 4,096 spp, seeds 141200 and 141201 (WL141 units).

The record budget is smaller than the canonical one per stage (about 26 to 30 million coupling records against 134
million rays per stage) and is not importance sampled. This is a deliberate, declared handicap: K4 tests the records at
this budget, and the result is reported whichever way it falls.

### 4.3 Experiments

- T (tests): `tests/test_coflo_records.py` with the carrier, surface, mesh-carrier and B1 transport test modules.
- E0 (stored units): the path-traced references and the canonical states P0 and C (two seeds, rest and edit) of WL141's
  primary run (`results/coflo141/primary/transport`, produced at 0cfc6d98's harness), copied with their hashes.
- E0b (canonical control, `run_canonical.py`): the canonical explicit-order states KP and KC at rest and at "both",
  two state seeds, on this batch's fixture, written in WL141's unit format.
- E1 (per arm, per record seed): records traced at rest; for each edit, (a) selective update from the rest tables,
  (b) full rebuild at the edited state, (c) the states s, b_1, b_2, R of both, (d) the tables compared record by record,
  (e) return to rest. Then the chain and the edit without a pose change. First seed only: camera images of the full,
  selective and stale states, per-patch maps, and the canonical coupling's b_2 at rest and at every edit with one seed
  (and at rest with a second seed).
- E2 (fidelity units): the record states at rest and at "both" (full rebuild), two record seeds, read by the camera
  and written in WL141's unit format, evaluated by WL141's `analyze141.transport` against the references.

### 4.4 Criteria

- K0: an update without a pose change traces no record (both tables, both seeds, both arms).
- K1 (soundness of the validity rule): for every edit, seed and arm, no record of the selectively updated source and
  coupling tables differs from the full rebuild at the edited state. "Differs": different validity, or receiver surface
  points more than 1e-4 apart (world units). In particular no kept record differs. The same for the tables at the end of
  the chain against the full "both" tables. Reported beside it: the count of bitwise identical records.
- K2 (same-architecture equality of states): for every edit, seed and arm, each of s, b_1, b_2 and R built from the
  selectively updated tables equals the one built from the fully rebuilt tables within a relative L2 of 1e-6 (float32
  moments; the accumulation order on the GPU is not fixed).
- K3 (return): after the edit is undone by a second selective update, no record differs from the rest tables (same
  meaning of "differs").
- K4 (estimator semantics and fidelity), per arm, at rest and at "both": with WL141's transport criterion unchanged —
  for the regions sphere, cube and rest of the image, RMSE of the records' H band against the reference
  <= 1.10 x the canonical control's RMSE + the records' own two-seed difference; and every flux order 2 .. 7 of the
  record state within 1 % of the canonical control's. The canonical control is KP / KC of E0b. Reported beside it, not
  criteria: the same comparison against the stored units P0 / C of WL141, and the control against those stored units
  (the effect of the response instance).
- tests: all focused tests of T pass.

Measurements (reported, no threshold):

- M1: share of records by cause (A, B, C), traced, actually changed (receiver address differs after the edit), traced but
  unchanged (the rule's conservatism), per table, edit and arm.
- M2: seconds of the full table rebuild, of the selective update (validity test, tracing), of applying the tables for
  all orders; table bytes; the canonical state build seconds of the control units for scale.
- M3: change of the transport values between rest and the edited state per patch (L1 difference over the patch's
  moments / mean patch L1 at rest), for s, b_1, b_2, R with the records, split into edited and stationary surfaces;
  shares of patches above 0, 1e-4, 1e-3, 1e-2 and 1e-1.
- M4: the same measure on b_2 of the canonical state-sampled coupling rebuilt with the same seed at the edited state,
  and its two-seed difference at rest; the records' two-seed difference at rest.
- M5: largest difference of the compiled response tensors between the rest fixture and each edited fixture (same
  compile seed): whether the intrinsic response depends on the pose.

### 4.5 Verdicts (mapping fixed here)

| Verdict | Statement | Holds when |
|---|---|---|
| V1 | The validity rule on joint endpoint records is sound under rigid edits: the kept records are the full rebuild's records | K0, K1, K3 and the tests |
| V2 | A state built from selectively updated records equals the same-architecture full rebuild at the edited state | K2 |
| V3 | The record-based coupling keeps the estimator's meaning and the fidelity of the canonical coupling on this fixture, at the declared budget | K4 for both arms and both poses |
| V4 | Economics of the selective update | measured only (M1, M2); no threshold |

V1, V2 and V3 are SUPPORTED or NOT SUPPORTED. No verdict adopts the records, changes the canonical coupling or says
anything about the Global generator, learned response, dielectric or medium domains, or scene scale.

### 4.6 Execution

One chain, `experiments/coflo142/run_all.sh <raw> <package>`, one GPU process of this batch at a time on the local RTX
5080, the GPU steps under `guard142.py`. Raw output in `results/coflo142/primary`, reviewer package in `evaluation/142`.
The chain stops at the first step that fails. Processes of another session (WL140) use the same GPU and CPU during
these runs, so every time in M2 is indicative; no criterion depends on a time.
