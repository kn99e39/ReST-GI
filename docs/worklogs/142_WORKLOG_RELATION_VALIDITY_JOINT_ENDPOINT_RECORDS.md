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

## 5. Execution record

Freeze commit: e50bf2c0 (on e78afd85). Not pushed.

### 5.1 First start of the chain, and Amendment 1 (the test step)

- The chain was started at 06:47:04 at e50bf2c0. Its first step, T, ended with return code 1: 44 of the 45 focused
  tests passed and `tests.test_coflo_transport_b1.TestResponseOperator.test_lambert_operator_is_passive_and_projected_uniform`
  failed (0.03106 against its bound 0.03). The chain stopped there, as designed. No other step had run and no unit
  existed.
- What that test is: a test of the response compiler from WL139 (7212cf93). It does not import the records. Its
  Lambert sampler draws from torch's unseeded global stream, and it bounds the largest deviation over 64 bins of a
  4,096-sample compile by 3 %. Measured after the failure, 200 repeats of the test's statistic in one process: median
  0.0207, range 0.0120 to 0.0414, 5 of 200 at or above 0.03. The test fails by its own sampling noise in about one run
  in forty. The same five modules run once more by hand: 45 of 45 passed.
- Amendment 1 (made before any confirmatory unit existed; my decision, the owner may rule otherwise). The output of the
  first attempt is kept (`results/coflo142/primary/regression/attempt1_regression.json`, `T_tests.attempt1.log`; the
  `status` file lists both starts). The chain was started again at 06:48:55 with nothing changed; it runs T again
  (45 of 45 passed at 06:49:12). The item "tests" of section 4.4 is read on the attempt of the chain that produced the
  results, and the first attempt is reported beside it. The test is not edited: it belongs to WL139, and its bound and
  seeding are outside this batch. If the item is read on the first attempt instead, V1 fails by that item alone; K0,
  K1 and K3 do not depend on it.

### 5.2 The run

- Second start 06:48:55, end 07:32:32, at e50bf2c0, steps in order: T (17 s), E0 (copy), E0b (21 min: KP units 45 to
  82 s of state build each, KC units 206 to 220 s), E1 arm P (4.7 min), E1 arm C (17.4 min), analysis, report. No step
  was stopped by the guard; the largest commit of one process was 22.1 GB and the least commit left to the system
  21.0 GB. Processes of another session used the same GPU during the run.
- Raw output `results/coflo142/primary` (not tracked); reviewer package `evaluation/142` (12 figures, `index.html`,
  `index.pdf`, `summary.json`, `manifest.json` with sha256 of the package files and of the raw sources).
- After the chain, one diagnostic outside the protocol was run for the reading of M2 (section 8, item 5).

## 6. Implementation fact

- `coflo/transport/records.py` exists as a candidate beside the canonical coupling: `SourceRecords`, `CouplingRecords`
  (`build`, `update`, `apply`, `snapshot`, `restore`) and `compare`. Nothing in the canonical build calls it;
  `coupling.py`, `compose.py`, `scene_state.py` and `layout.py` are unchanged. `tests/test_coflo_records.py` holds 7
  tests.
- Tables of the run: arm P 288 patches, 33,554,432 source records (1,312 MiB) and 18,874,368 coupling records
  (522 MiB); arm C 312 patches, 33,554,432 source records and 20,447,232 coupling records (566 MiB). 65,536 coupling
  records per patch (256 / 768 / 1,280 / 1,792 per bin of the four rings); 98.8 % of the coupling records have a
  receiver endpoint.
- The record state is not the canonical state of the package. Nothing is adopted and no central document is changed.

## 7. Measurement

### 7.1 Criteria

| Criterion | Arm P | Arm C | All |
|---|---|---|---|
| K0 an update without a pose change traces nothing | holds | holds | holds |
| K1 selective tables equal the full rebuild (and the chain) | holds | holds | holds |
| K2 states equal within 1e-6 | holds | holds | holds |
| K3 return to rest | holds | holds | holds |
| K4 fidelity against the canonical control | holds | holds | holds |
| tests (attempt that produced the results; first attempt 44 of 45, section 5.1) | | | 45 of 45 |

### 7.2 K0 to K3

Both record seeds give the same counts to the digits shown, so one row stands for both.

| Arm | Edit | Source records kept | kept and different from the full rebuild | Coupling records kept | kept and different | Records of the selective tables bitwise identical to the full rebuild (source / coupling) | Largest relative L2 of a state, selective against full (two seeds) |
|---|---|---|---|---|---|---|---|
| P | nudge | 87.3 % | 0 | 66.2 % | 0 | all / all | 6.7e-08, 6.8e-08 |
| P | sphere_far | 79.1 % | 0 | 64.7 % | 0 | all / all | 6.8e-08, 6.9e-08 |
| P | cube_turn | 92.8 % | 0 | 84.5 % | 0 | all / all | 6.7e-08, 6.8e-08 |
| P | both | 66.8 % | 0 | 48.8 % | 0 | all / all | 6.8e-08, 6.9e-08 |
| C | nudge | 87.3 % | 0 | 61.1 % | 0 | all / all | 6.9e-08, 6.8e-08 |
| C | sphere_far | 79.1 % | 0 | 59.7 % | 0 | all / all | 7.0e-08, 6.7e-08 |
| C | cube_turn | 92.8 % | 0 | 85.3 % | 0 | all / all | 6.7e-08, 6.9e-08 |
| C | both | 66.8 % | 0 | 45.0 % | 0 | all / all | 6.9e-08, 6.8e-08 |

- "all": 33,554,432 of 33,554,432 source records and 18,874,368 (P) or 20,447,232 (C) coupling records are bitwise
  identical between the selectively updated table and the full rebuild; no record is merely within the tolerance and
  none differs.
- Chain rest → nudge → sphere_far → both against the full "both" tables: all records bitwise identical, both tables,
  both seeds, both arms.
- Return to rest after each edit: no record differs from the rest tables (16 cases, both tables).
- Edit without a pose change: 0 records traced, 0.5 ms.

### 7.3 M1: what the rule selects (mean of the two record seeds; shares of all records of the table)

| Arm | Edit | Table | A sender edited | B hit on an edited surface | C segment through the edited box | Traced again | Receiver endpoint changed | Traced again, unchanged |
|---|---|---|---|---|---|---|---|---|
| P | nudge | source | 0.0 % | 6.5 % | 6.1 % | 12.7 % | 7.6 % | 5.1 % |
| P | nudge | coupling | 25.0 % | 4.6 % | 4.3 % | 33.8 % | 29.9 % | 3.9 % |
| P | sphere_far | source | 0.0 % | 6.5 % | 14.4 % | 20.9 % | 13.0 % | 7.9 % |
| P | sphere_far | coupling | 25.0 % | 4.6 % | 5.8 % | 35.3 % | 32.2 % | 3.2 % |
| P | cube_turn | source | 0.0 % | 4.3 % | 2.9 % | 7.2 % | 5.0 % | 2.2 % |
| P | cube_turn | coupling | 8.3 % | 4.8 % | 2.4 % | 15.5 % | 13.6 % | 1.9 % |
| P | both | source | 0.0 % | 10.9 % | 22.3 % | 33.2 % | 20.9 % | 12.2 % |
| P | both | coupling | 33.3 % | 8.3 % | 9.6 % | 51.2 % | 46.0 % | 5.3 % |
| C | nudge | source | 0.0 % | 6.5 % | 6.1 % | 12.7 % | 7.6 % | 5.1 % |
| C | nudge | coupling | 30.8 % | 4.2 % | 3.9 % | 38.9 % | 35.3 % | 3.6 % |
| C | sphere_far | source | 0.0 % | 6.5 % | 14.4 % | 20.9 % | 13.0 % | 7.9 % |
| C | sphere_far | coupling | 30.8 % | 4.2 % | 5.3 % | 40.3 % | 37.4 % | 2.9 % |
| C | cube_turn | source | 0.0 % | 4.3 % | 2.9 % | 7.2 % | 5.0 % | 2.2 % |
| C | cube_turn | coupling | 7.7 % | 4.7 % | 2.4 % | 14.7 % | 12.9 % | 1.9 % |
| C | both | source | 0.0 % | 10.9 % | 22.3 % | 33.2 % | 20.9 % | 12.2 % |
| C | both | coupling | 38.5 % | 7.7 % | 8.9 % | 55.0 % | 50.1 % | 4.9 % |

The share A is the share of patches on the edited objects (sphere 72 of 288 patches in arm P, 96 of 312 in arm C; cube
24): every patch holds the same number of records.

### 7.4 M2: seconds (mean of the two record seeds; another session used the GPU; indicative)

| Arm | Edit | Table | Validity test | Tracing the selected records | Full rebuild of the table |
|---|---|---|---|---|---|
| P | nudge | source / coupling | 0.08 / 0.14 | 0.12 / 0.19 | 0.56 / 0.50 |
| P | sphere_far | source / coupling | 0.08 / 0.14 | 0.18 / 0.19 | 0.56 / 0.50 |
| P | cube_turn | source / coupling | 0.08 / 0.17 | 0.13 / 0.10 | 0.58 / 0.51 |
| P | both | source / coupling | 0.11 / 0.13 | 0.27 / 0.28 | 0.57 / 0.50 |
| C | nudge | source / coupling | 0.08 / 0.20 | 3.19 / 6.87 | 3.63 / 7.32 |
| C | sphere_far | source / coupling | 0.09 / 0.20 | 4.64 / 6.88 | 5.02 / 7.34 |
| C | cube_turn | source / coupling | 0.09 / 5.50 | 0.14 / 0.51 | 3.54 / 7.31 |
| C | both | source / coupling | 0.12 / 0.13 | 4.71 / 7.03 | 5.03 / 7.33 |

- Both tables together, selective against full: arm P 0.5 to 0.8 s against 1.1 s; arm C 10.3 to 12.0 s against 11.0 to
  12.4 s when the sphere is edited, 6.2 s against 10.9 s for cube_turn.
- Applying the tables for all orders (s, b_1, ..., b_7): 3.4 s (arm P) and 3.7 s (arm C), the same after a selective
  update and after a full rebuild, because it is the same operation.
- For scale, the canonical state-sampled coupling: one stage (32 launches of 2^22 packets) 11.2 s (arm P) and 50 to
  64 s (arm C); the six stages of the explicit-order state of the control units 45 to 82 s (arm P) and 206 to 220 s
  (arm C). The record state from nothing (tracing both tables and applying them): 4.6 s (arm P), 14.6 to 16.0 s (arm C).
- Pose update of the mesh carrier: 1 ms.

### 7.5 M3 and M4: how much the transport values change (first record seed)

Share of the stationary patches whose state changes by more than 1 % of the mean patch L1, and the total relative L1
change over all patches.

| Arm | Edit | s | b_1 | b_2 (records) | b_2 (canonical, same seed) | R (records) | s total | b_2 total (records) | b_2 total (canonical) | R total |
|---|---|---|---|---|---|---|---|---|---|---|
| P | nudge | 7.4 % | 7.4 % | 65.7 % | 70.4 % | 54.2 % | 4.81 % | 2.40 % | 2.28 % | 1.61 % |
| P | sphere_far | 12.5 % | 12.5 % | 92.1 % | 93.1 % | 93.1 % | 25.90 % | 14.42 % | 14.39 % | 7.53 % |
| P | cube_turn | 5.3 % | 4.9 % | 47.0 % | 56.1 % | 23.5 % | 7.90 % | 2.22 % | 2.33 % | 1.61 % |
| P | both | 22.4 % | 22.4 % | 100.0 % | 100.0 % | 100.0 % | 41.56 % | 18.94 % | 18.82 % | 11.58 % |
| C | nudge | 7.4 % | 7.4 % | 69.0 % | 73.1 % | 56.9 % | 4.92 % | 2.45 % | 2.29 % | 1.64 % |
| C | sphere_far | 12.5 % | 12.5 % | 92.6 % | 93.1 % | 93.5 % | 25.90 % | 14.46 % | 14.41 % | 7.56 % |
| C | cube_turn | 4.9 % | 4.5 % | 43.8 % | 52.1 % | 27.8 % | 7.90 % | 2.21 % | 2.33 % | 1.61 % |
| C | both | 22.9 % | 22.4 % | 100.0 % | 100.0 % | 100.0 % | 41.56 % | 18.98 % | 18.85 % | 11.61 % |

Two builds of the same geometry with different seeds, b_2 at rest: canonical coupling, total difference 0.78 % (P) and
0.80 % (C), 33.3 % and 37.2 % of the patches above 1 %; records with the two record seeds, 3.22 % and 3.26 %, 96.9 %
and 90.1 % of the patches above 1 %. The record columns of the table compare two poses with the same record seed: the
kept records are identical, so those differences contain no sampling noise of the kept part.

### 7.6 K4: fidelity (H band of the camera against the path-traced reference; RMSE relative to the reference level)

Criterion: records against the canonical control with the same compiled response (KP, KC).

| Arm | Pose | Region | Records | Canonical control | Record-seed floor | Bound 1.10 x control + floor | |
|---|---|---|---|---|---|---|---|
| P | rest | sphere | 1.486 % | 1.508 % | 0.086 % | 1.746 % | holds |
| P | rest | cube | 1.761 % | 1.809 % | 0.077 % | 2.066 % | holds |
| P | rest | rest of the image | 1.495 % | 1.489 % | 0.100 % | 1.738 % | holds |
| P | edit | sphere | 1.090 % | 1.081 % | 0.042 % | 1.231 % | holds |
| P | edit | cube | 1.151 % | 1.193 % | 0.077 % | 1.389 % | holds |
| P | edit | rest of the image | 1.127 % | 1.155 % | 0.113 % | 1.383 % | holds |
| C | rest | sphere | 1.521 % | 1.552 % | 0.091 % | 1.799 % | holds |
| C | rest | cube | 1.784 % | 1.821 % | 0.076 % | 2.080 % | holds |
| C | rest | rest of the image | 1.411 % | 1.410 % | 0.106 % | 1.657 % | holds |
| C | edit | sphere | 1.071 % | 1.073 % | 0.049 % | 1.229 % | holds |
| C | edit | cube | 1.157 % | 1.217 % | 0.084 % | 1.424 % | holds |
| C | edit | rest of the image | 1.226 % | 1.240 % | 0.134 % | 1.499 % | holds |

Flux of the orders 2 to 7, records / control - 1: between +0.003 % and +0.015 % for every order, arm and pose (bound
1 %).

Reported, not criteria:

- Records against the stored canonical units of WL141 (P0, C): 11 of the 12 region rows hold. Arm C at "both", sphere:
  records 1.071 %, stored 0.885 %, bound 1.023 %: does not hold. Arm C at rest, sphere: 1.521 % against 1.356 %, bound
  1.583 %: holds. Flux within 0.06 %.
- The canonical control against the stored canonical units (two canonical states that differ in the instance of the
  compiled response and nothing else): arm C sphere at rest 1.552 % against 1.356 % (bound 1.506 %) and at "both"
  1.073 % against 0.885 % (bound 1.001 %) do not hold; the other 10 rows hold. Two-seed difference of the control units
  0.012 % to 0.031 %; flux within 0.06 %.
- Mean bias of the H band on the sphere, arm C at rest: control -1.452 %, records -1.416 %, stored -1.252 %.

### 7.7 M5

Largest difference of the compiled response tensors between the rest fixture and each edited fixture, same compile
seed: 1.2e-07 for every edit and both arms (one unit of float32 round-off). The compiled response does not depend on
the pose.

## 8. Observation

1. On this fixture the validity rule kept no record that the full rebuild traces differently: 0 of 33.6 million source
   records and 0 of 18.9 / 20.4 million coupling records, in 4 edits x 2 seeds x 2 arms, in the chain and on the return
   to rest. The selectively updated tables are bitwise the fully rebuilt tables.
2. The states built from the two tables agree to 7e-08 (the applications are the same computation on the same tables;
   the remainder is the GPU's accumulation order).
3. The rule traced 14.7 % to 55.0 % of the coupling records and 7.2 % to 33.2 % of the source records again. Between
   1.9 % and 5.3 % of the coupling records and 2.2 % to 12.2 % of the source records were traced and found unchanged.
   The largest part of the coupling selection is cause A, which equals the share of patches on the edited objects.
4. Fidelity: with the same compiled response, the record state and the canonical explicit-order state give the same
   region errors against the reference within the record-seed floor, in both arms and at both poses, and the same
   fluxes within 0.015 %. The record state uses one table of 18.9 / 20.4 million uniformly drawn records at every
   order; the canonical state draws 134 million packets per stage in proportion to the state.
5. Seconds. In arm P the selective update takes about half of the full rebuild. In arm C it takes about as long as the
   full rebuild whenever the sphere is edited, and for cube_turn the validity test alone takes 5.5 s. Diagnostic after
   the run (outside the protocol; `carrier.rays` and the trace-and-address step timed apart for 2^20 coupling records
   of one sender surface, arm C, rest): evaluating the sender rays takes 0.93 s on the mesh sphere, 0.04 s on the mesh
   cube and 0.007 s on a wall; tracing and addressing take 0.03 to 0.16 s. The 6.3 million records of the mesh sphere
   therefore cost about 5.6 s in sender-ray evaluation, whether they are traced (sphere edited: cause A) or tested by
   rule C (cube edited). The table does not store the sender ray; it is evaluated from the address.
6. Values. A rigid edit changes s and b_1 on 4.5 % to 22.9 % of the stationary patches by more than 1 %, b_2 on 43.8 %
   to 100 % and R on 23.5 % to 100 %. After the tables are updated the states are recomputed in full by applying the
   tables (3.4 to 3.7 s for all orders).
7. Response instance. The stored canonical units of WL141 were each built with their own compile of the Lambert
   response from unseeded draws. A canonical state built with one seeded response differs from them in the sphere
   region's RMSE by 0.12 % (arm P) and 0.20 % (arm C) of the reference level at rest, and in arm C by 0.19 % at
   "both" and by 0.20 % in mean bias; the two-seed difference of the canonical state itself is 0.012 % to 0.031 %.
   WL141A's room units were built through the same function.
8. Per-patch sampling noise of b_2 at this budget is about four times the canonical one (3.2 % against 0.8 % total
   two-seed difference); in the camera's H band the record-seed floor is 0.04 % to 0.13 % of the reference level.

## 9. Verdicts (mapping of section 4.5)

| Verdict | Outcome |
|---|---|
| V1 validity rule sound under rigid edits | SUPPORTED (K0, K1, K3 hold; tests 45 of 45 on the producing attempt; first attempt 44 of 45, section 5.1) |
| V2 selective update equals the same-architecture full rebuild | SUPPORTED (K2) |
| V3 the record coupling keeps the estimator's meaning and the canonical fidelity at the declared budget | SUPPORTED (K4, control as stated in section 4 before the freeze) |
| V4 economics | MEASURED (sections 7.3, 7.4) |

## 10. Interpretation (mine, apart from the verdicts)

- What the batch establishes is narrow and exact: for rigid edits of carrier surfaces in this room, the three causes
  A, B and C are a sufficient invalidation rule for ray records whose sender endpoint is an object-local address. The
  equality is bitwise, so V1 and V2 do not rest on a tolerance.
- Exact reuse lives in the geometry-dependent tables, not in the transport values. From the second order on most
  stationary patches change by more than 1 % after any of the four edits (observation 6), so a selective update of
  values has little exact support in a closed room; what is saved is tracing and addressing.
- Whether that saving is worth anything depends on the carrier. With analytic surfaces tracing is so cheap (1.1 s for
  both tables) that halving it matters little next to the 3.4 s of applying the tables. With the mesh carrier the
  cost is dominated by evaluating sender rays on the curved mesh, which the rule does not avoid (observation 5).
  Storing the sender ray in the record (24 more bytes) or a cheaper chart evaluation would change that; neither was
  tried.
- The fidelity result says the record estimator is a correct estimator of the same coupling at about one seventh of
  the rays per stage. It says nothing about variance in harder states: the draw is uniform in the measure, and the
  per-patch noise is already four times the canonical one here (observation 8).
- The dev failure of the first K4 draft and observation 7 are the same fact: in this family of fixtures the compile
  of the response is a noise source of 0.1 % to 0.2 % on a region, larger than state-seed noise. Comparisons between
  arms in WL141 and WL141A whose units each compiled their own response carry that spread. I did not re-evaluate
  those batches.
- The verdict V1 depends on how the item "tests" is read (section 5.1). The failing test is unrelated to the records
  and fails by its own sampling noise in about one run in forty.

## 11. Unresolved and limits

- One fixture: a closed diffuse room with two objects, physical Lambert response, depth 8. No learned response, no
  dielectric or medium domain, no domain exits kept as rays, no emitter edit, no non-rigid edit, no change of the
  partition.
- Scale: the coupling table takes 1.8 MiB per patch at this budget (566 MiB for 312 patches). Nothing was measured on
  a scene with thousands of patches; the count per patch was not tuned.
- Rule C uses the tracer's bounding box of the edited shape; its conservatism (up to 12.2 % of the source records)
  was measured only for these two objects.
- One table is applied at every order. No bias beyond the seed floor was seen in the fluxes or the H band; the
  correlation between orders was not measured separately.
- The value update is a full recomputation. Selective or incremental value updates were not attempted.
- The cost of sender rays on the mesh carrier (observation 5) and the response-instance spread (observation 7) are
  measured facts without a follow-up here.
- Seconds were taken while another session used the same GPU.

## 12. Architecture verdict and reproducibility

- Architecture: unchanged. The canonical coupling, the canonical state build and the central documents are as before
  this batch. `records.py` is a tested candidate; its adoption, the classification of this batch and its number are
  the owner's decisions. No successor is authorised by this record.
- Revisions: freeze e50bf2c0 on e78afd85 (branch `Canonical_CoFLO`, worktree `C:/Projects/ReST-GI_wt141`), not
  pushed. Environment as in section 0.
- Seeds: record seeds 142001 / 142002 (coupling stream seed + 7), response compile 142900, canonical state seeds
  141001 / 141002, camera 141100, references 141200 / 141201 (stored units of WL141, hashes in
  `results/coflo142/primary/control.json`).
- To reproduce: `bash experiments/coflo142/run_all.sh <raw> <package>`; the tables of section 7 are those of
  `evaluation/142/summary.json` and `index.html`.
