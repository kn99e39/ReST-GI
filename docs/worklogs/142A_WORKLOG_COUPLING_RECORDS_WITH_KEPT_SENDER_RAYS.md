# WL142A (provisional number) — Coupling records that keep their sender rays: does a selective update avoid work on the mesh carrier?

Append-only record. Sections are added in order; earlier sections are not rewritten.

## 0. Start

- Date: 2026-12-24 (work began about 07:45 local time, after the results of WL142 and WL143 were committed).
- Authority: owner message of 2026-12-24, about 04:15: after the WL141A chain, do not wait for review or approval; until
  11:00 decide by my own judgment the next step that the roadmap needs and carry it out; no questions, the owner is
  asleep. This go-ahead covers this morning's work only. It does not cover a push, adoption into the central documents,
  a server or a successor.
- Number: 142A is my proposal: a dependent follow-up of WL142 (same mechanism, same fixture, one of its recorded open
  facts). The owner decides the classification.
- Worktree `C:/Projects/ReST-GI_wt141`, branch `Canonical_CoFLO`, on top of b583cee3 (WL143 results).
- Machine: the local PC only (RTX 5080 16 GB, Windows 11), Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3 `cuda_ad_rgb`
  (`.venv-cu128`). No server.
- Files: `coflo/transport/records.py` (created in WL142) gets one optional mode; its default behaviour is unchanged.
  New files under `experiments/coflo142a/`. The harnesses of WL141, WL141A, WL142 and WL143 are imported, not edited.
  No file of WL140 (`layout.py`, `scene_state.py`, `compose.py`, `coupling.py`) is touched.

## 1. Why this step, and its scope

Roadmap gate 2 asks to "qualify joint endpoint records and conservative invalidation" and to "separate semantic
addresses from storage"; gate 4 asks to "establish actual avoided work". WL142 qualified the invalidation rule (the
selectively updated tables were bitwise the full rebuild's) but left one fact open (WL142 sections 8 and 11): on the
mesh carrier a selective update avoided almost no work when the sphere was edited. Its coupling table took 7.1 s
against 7.3 s for the full rebuild, although only 39 % to 55 % of the records were traced. A diagnostic after that run
attributed it to the sender rays: a record held only its sender address, every use evaluated the ray from the address
(`carrier.rays`), and on the mesh sphere that evaluation costs about 0.9 s per 2^20 records, more than tracing them.

Gate 3 cannot go further without the owner (WL143 measured the generator's dependencies; a redesign needs a
separately approved experiment). Gate 4 needs "actual avoided work", and for the mesh carrier, which is the carrier
general scenes use, WL142 showed none. So the step that the track needs next, and that stays inside what WL142
already opened, is this question:

> If a coupling record keeps its sender ray in the object frame of its surface, is the selective update still exact,
> is it still the same estimator, and does its cost on the mesh carrier then follow what it traces?

Scope: the coupling table of WL142 only (the source table has no sender address; its rays come from the emitter).
Same fixture, arms, edits, budgets and seeds as WL142. No change to the canonical coupling, the Global generator, the
response or any learned component. This is not a runtime optimization of the canonical build (the roadmap pauses
that): the records are a candidate mechanism beside it, and the question is whether its selective update has the
property gate 4 asks about. Nothing here is adopted.

## 2. Mechanism

`CouplingRecords(..., rays="stored")` (`coflo/transport/records.py`):

- At the first build the sender ray of every record is evaluated from its address at the carrier's current poses
  (`carrier.rays`, as before) and mapped into the object frame of its surface with the inverse of the surface's pose
  matrix: origin and direction, float32, 24 bytes per record.
- Every later use (tracing in `build` and `update`, the segment test of rule C) maps the kept ray to the world with
  the surface's current pose matrix and normalizes the direction. No chart is evaluated.
- The sender address (patch, bin, q) stays the semantic endpoint: `apply` reads the outgoing state there, exactly as
  before. The kept ray is a copy of what the carrier returns for that address. The carrier contract says the ray of
  an address is attached rigidly to its object, so a rigid edit does not change the kept ray; it differs from the
  evaluated ray only by the rounding of its storage and of one more matrix product.
- The receiver endpoint, the validity rule (A, B, C), versions, `snapshot`, `restore`, `compare` and `apply` are
  unchanged. With the default `rays="address"` the table is the one of WL142; the only edit on that path is a
  `torch.cuda.synchronize()` before `update` starts its clock.

What this does not do: the kept ray is not a second definition of the sender endpoint. If a carrier's address-to-ray
map changed (another partition, a non-rigid edit), the kept rays would have to be evaluated again; nothing here
detects that beyond the existing address-layout check.

Consequences to measure:

- Exactness of the rule is a property of one table. With kept rays the selective update and the full re-trace use
  the same kept rays, so they should again agree bitwise.
- Against the table with evaluated rays the receiver endpoints can differ by rounding: almost every record lands on
  the same surface point within the tolerance, and a few flip across a silhouette or a patch boundary.
- A table that starts at another pose evaluates its rays there; its kept rays can differ in the last bit from a table
  that started at rest. So kept-ray tables are reproducible given the pose at which they were first built.

## 3. Primary protocol (declared before the confirmatory runs)

### 3.1 Fixture, arms, edits, budgets, seeds

Those of WL142 section 4.1 and 4.2, through `lib142` unchanged: the WL141 room, arms P (analytic sphere and box) and
C (mesh carrier of the WL141 candidate), poses rest, nudge, sphere_far, cube_turn, both; coupling records 1,024 per
(patch, bin) on average, source records 8 launches of 2^22; depth 8; record seeds 142001 and 142002 (coupling seed =
record seed + 7); response compiled once at rest with seed 142900 and used at every pose; camera 256 x 256, 256 spp,
4 passes for the units, 1 pass for the images.

Per arm and record seed two coupling tables with the same addresses: "evaluated rays" (`rays="address"`, the table
of WL142) and "kept rays" (`rays="stored"`). The source table is the one of WL142, updated selectively.

### 3.2 Experiments

- T: focused tests: `tests.test_coflo_records` (with one new test of the kept rays), `tests.test_coflo_carrier_contract`,
  `tests.test_coflo_surfaces`, `tests.test_coflo_mesh_carrier`. `tests.test_coflo_transport_b1` is not part of this
  item: nothing it covers is touched, and one of its tests draws unseeded samples and fails by its own noise in about
  one run in forty (WL142 section 5.1).
- E0: copy the stored units of WL142 (references, canonical control KP / KC, record units RP / RC) with their hashes.
- E1, per arm and seed (`run_rays.py`): build both tables at rest (first build; then every record again). For each
  edit, from the rest tables: selective update of the kept-ray table; every record of it again at the edited state;
  the same two steps for the evaluated-ray table; states s, b_1, b_2, R from each; return to rest by a second
  selective update. Then the chain rest - nudge - sphere_far - both, an update without a pose change, and at "both" a
  kept-ray table started at the edited pose. Units `SP` / `SC` (WL141 format) at rest and at "both" (the latter from
  the selectively updated table). Camera images of every edit for the first seed.
- E2 (`run_cost.py`): per arm at rest, per sender group (sphere, cube, walls), seconds per 2^20 records of drawing the
  addresses, evaluating the rays, reading the kept rays, tracing, and addressing the receivers by receiver group.

### 3.3 Criteria

- J0: an update without a pose change traces no record (kept-ray table, both seeds, both arms).
- J1 (the rule stays sound with kept rays): for every edit, seed and arm, no record of the selectively updated
  kept-ray table differs from that table traced in full at the edited state ("differs" as in WL142 K1: different
  validity, or receiver points more than 1e-4 apart); no kept record differs; the same at the end of the chain against
  the full table of "both", and against the rest table after the return. Reported: the count of bitwise identical
  records.
- J2: for every edit, seed and arm, each of s, b_1, b_2, R from the selectively updated kept-ray table equals the one
  from the fully traced kept-ray table within a relative L2 of 1e-6.
- J3 (the kept ray is the address's ray): at rest and at "both" the largest difference between kept and evaluated
  sender rays is at most 1e-5 (origin in world units, and direction); at rest and for every edit the share of records
  whose receiver differs between the kept-ray table and the evaluated-ray table (full rebuild) is at most 1e-4; and
  every state from the kept-ray table is within a relative L2 of 1e-3 of the state from the evaluated-ray table.
  Reasons for the numbers, fixed before any run: float32 rounding of coordinates of order 1 to 5 is about 1e-7 to
  6e-7, so 1e-5 leaves a factor of ten or more; 1e-3 is about one thirtieth of the records' own two-seed difference
  of b_2 (3.2 %, WL142).
- J4 (estimator and fidelity): with WL141's transport criterion unchanged, per arm at rest and at "both": for the
  regions sphere, cube and rest of the image, RMSE of the H band of the kept-ray record state against the reference
  <= 1.10 x the canonical control's RMSE + the record state's own two-seed difference; every flux order 2 .. 7 within
  1 % of the control's. Control: KP / KC of WL142 (same compiled response).
- J5 (the cost follows what is traced), arm C: for every edit and seed, (validity test seconds + tracing seconds of
  the selective update) / (seconds of tracing every record of the same kept-ray table at the same pose) <= share of
  the records traced again + 0.15. Arm P is reported, not a criterion (its table traces in half a second and fixed
  overheads dominate). The same ratio of the evaluated-ray table is reported beside it.
- tests: all tests of T pass.

Measurements (reported, no threshold):

- M1: seconds of the first build, of evaluating and keeping the rays, of tracing every record again, of the validity
  test and of the tracing of each selective update, for both tables, in the same process.
- M2: table bytes; shares by cause; counts of identical / same-point / different records in every comparison,
  including the table started at the edited pose.
- M3: the decomposition of E2.

### 3.4 Verdicts (mapping fixed here)

| Verdict | Statement | Holds when |
|---|---|---|
| V1 | With kept sender rays the selective update is exact against the same table traced in full | J0, J1, J2 and the tests |
| V2 | The kept-ray table is the same estimator as the evaluated-ray table: same rays within rounding, same states within 1e-3, same fidelity against the canonical control | J3 and J4 |
| V3 | On the mesh carrier the cost of the selective update follows the share of records it traces | J5 |
| V4 | Economics (seconds, bytes, decomposition) | measured only (M1 to M3) |

V1, V2 and V3 are SUPPORTED or NOT SUPPORTED. No verdict adopts the records or the kept rays, changes the canonical
coupling, or says anything about the Global generator, learned response, dielectric or medium domains or scene scale.

### 3.5 Execution

One chain, `experiments/coflo142a/run_all.sh <raw> <package>`, one GPU process of this batch at a time on the local
RTX 5080, the GPU steps under WL142's `guard142.py`. Raw output `results/coflo142a/primary`, reviewer package
`evaluation/142A`. The chain stops at the first step that fails. J5 is a ratio of two times taken back to back in one
process on the same table; other sessions may use the GPU, so absolute seconds are indicative.

### 3.6 Development notes (before the freeze)

- Probe at full scale with a development seed (record seed 142901, both arms, `results/coflo142a/dev1`; this seed is
  not a primary seed): one seed takes 361 s (arm C) and 131 s (arm P); E2 takes under a minute. Expected chain: about
  20 minutes.
- What the probe showed, for the record (development values, not results): every selectively updated kept-ray table
  was bitwise the fully traced one, also after the chain and the return; kept and evaluated rays differed by at most
  6e-8; 6 to 14 records of 18.9 M / 20.4 M had a different receiver between the two tables, and the states differed by
  at most 2.7e-5.
- J5 was written while the arm C probe was running, before its rows were read. The rows read afterwards give a ratio of
  0.83 to 0.90 for the three edits that move the sphere, against bounds of 0.54 to 0.70, and 0.16 for cube_turn
  against 0.30. The criterion is not changed. E2 was added so that the run says where the remaining seconds are (in
  the probe: addressing receivers on the mesh sphere, about 1.5 microseconds per hit, which is paid for exactly the
  records that cause B selects).
- The clock of `run_cost.py` first used `torch.cuda.synchronize()` only; `dr.sync_thread()` was added so that a
  pending Dr.Jit kernel is not charged to the next span. Timer resolution on this machine is about 0.5 ms.
- `records.py`: `update` now synchronizes the GPU before it starts its clock (both ray modes), so its validity-test
  seconds do not include work queued before the call.
- Figures checked on the probe output (`results/coflo142a/dev1/pkg`); no change to scales: the transport error scale
  is that of the WL141 package.
