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

## 4. Execution record

- Freeze commit 6babd58b (on b583cee3). Not pushed.
- One chain, started 08:00:59 and ended 08:16:16 at 6babd58b with a clean tree, steps in order: T (6 s, 42 of 42
  tests), E0 (copy of 24 units of WL142), E1 arm P (4.0 min), E1 arm C (10.8 min), E2 (15 s), analysis, report. No
  step was repeated, no amendment was made, the guard stopped nothing. Largest commit of one process 18.7 GB, least
  commit left to the system 24.8 GB.
- Raw output `results/coflo142a/primary` (not tracked); reviewer package `evaluation/142A` (9 figures, `index.html`,
  `index.pdf`, `summary.json`, `manifest.json` with sha256 of the package files and of the raw sources).
- The GPU showed no other load when the chain started; I did not measure other sessions' use during it.

## 5. Implementation fact and checks

- `CouplingRecords(..., rays="stored")` exists in `coflo/transport/records.py`; the default is `rays="address"`.
  `tests/test_coflo_records.py` holds 8 tests. Nothing in the canonical build calls the records.
- Check that the default path is the table of WL142: for the same seeds, the evaluated-ray tables of this run select
  and change exactly the records WL142 reported (causes A, B, C, traced and changed counts equal in all 16 edit
  rows; source table equal as well). Their selective updates again equal their full rebuilds (0 different in 16
  rows).
- The kept-ray tables select the same records up to one: in 4 of 16 rows the count of traced records differs from
  the evaluated-ray table by 1 (a rounding flip of one hit).

## 6. Measurement

### 6.1 Criteria

| Criterion | Arm P | Arm C | All |
|---|---|---|---|
| J0 an update without a pose change traces nothing | holds | holds | holds |
| J1 selective table equals the fully traced table (edits, chain, return) | holds | holds | holds |
| J2 states equal within 1e-6 | holds | holds | holds |
| J3 kept ray equals the evaluated ray within the declared bounds | holds | holds | holds |
| J4 fidelity against the canonical control | holds | holds | holds |
| J5 selective seconds / full seconds <= traced share + 0.15 | reported | does not hold | does not hold |
| tests | | | 42 of 42 |

### 6.2 J0 to J2 (kept rays)

In all 16 rows (4 edits x 2 seeds x 2 arms) the selectively updated table is bitwise identical to the same table
traced in full at the edited state: 18,874,368 of 18,874,368 records (arm P) and 20,447,232 of 20,447,232 (arm C);
no kept record differs. The same after the chain rest - nudge - sphere_far - both against the full table of "both",
and after the return to rest against the rest table (all records identical in every row). The largest relative L2
between the states of the two tables is 7.0e-8. An update without a pose change traced no record.

### 6.3 J3: kept ray against evaluated ray

| Arm | Largest ray difference, origin / direction (rest and "both") | Records with a different receiver, of all records | Share | Largest relative L2 of a state |
|---|---|---|---|---|
| P | 4.5e-8 / 6.4e-8 | 2 to 8 of 18,874,368 | up to 4.2e-7 | 3.6e-5 |
| C | 4.5e-8 / 4.8e-8 | 6 to 12 of 20,447,232 | up to 5.9e-7 | 2.0e-5 |

- Bounds: 1e-5 (rays), 1e-4 (share), 1e-3 (states).
- About 38 % of the records have a bitwise identical receiver in the two tables; the others land on the same surface
  point within 1e-4.
- A kept-ray table started at the edited pose "both", against the table started at rest and updated selectively: no
  record with a different receiver in any of the four cases; bitwise identical records 15.79 M of 18.87 M (arm P,
  both seeds) and 20,447,232 / 20,447,229 of 20,447,232 (arm C).

### 6.4 M1 and J5: seconds of the coupling table (mean of the two record seeds)

| Arm | Edit | Traced again | Evaluated rays: test / tracing / full rebuild | selective / full | Kept rays: test / tracing / full | selective / full (each seed) | Bound of J5 |
|---|---|---|---|---|---|---|---|
| P | nudge | 33.8 % | 0.15 / 0.20 / 0.51 | 0.67 | 0.06 / 0.15 / 0.41 | 0.52 / 0.52 | (0.49) |
| P | sphere_far | 35.3 % | 0.15 / 0.20 / 0.51 | 0.68 | 0.07 / 0.17 / 0.42 | 0.57 / 0.57 | (0.50) |
| P | cube_turn | 15.5 % | 0.17 / 0.10 / 0.51 | 0.52 | 0.08 / 0.08 / 0.41 | 0.38 / 0.39 | (0.31) |
| P | both | 51.2 % | 0.13 / 0.28 / 0.51 | 0.81 | 0.06 / 0.22 / 0.42 | 0.67 / 0.69 | (0.66) |
| C | nudge | 38.9 % | 0.20 / 6.87 / 7.32 | 0.97 | 0.07 / 1.33 / 1.68 | 0.83 / 0.84 | 0.54 |
| C | sphere_far | 40.3 % | 0.20 / 6.88 / 7.34 | 0.97 | 0.06 / 1.33 / 1.68 | 0.83 / 0.83 | 0.55 |
| C | cube_turn | 14.7 % | 5.51 / 0.51 / 7.32 | 0.82 | 0.09 / 0.18 / 1.67 | 0.16 / 0.16 | 0.30 |
| C | both | 55.0 % | 0.14 / 7.04 / 7.33 | 0.98 | 0.06 / 1.43 / 1.67 | 0.89 / 0.89 | 0.70 |

- J5 holds for cube_turn and does not hold for the three edits that move the sphere (arm C). Arm P is not a
  criterion; its ratios are 0.03 to 0.08 above the bound that arm C has.
- Absolute seconds, arm C, selective update of the coupling table: 7.07 / 7.08 / 6.02 / 7.18 s with evaluated rays,
  1.40 / 1.40 / 0.27 / 1.49 s with kept rays (nudge / sphere_far / cube_turn / both). Tracing every record again:
  7.32 s against 1.67 s. Arm P: 0.27 to 0.42 s against 0.16 to 0.28 s; every record again 0.51 s against 0.41 s.
- First build: 7.33 s (evaluated) and 7.44 s (kept, of which 5.77 s evaluate and keep the rays) on arm C; 0.51 s and
  0.63 s (0.22 s) on arm P.
- Table bytes: 522 -> 954 MiB (arm P), 566 -> 1,034 MiB (arm C); per patch 1.8 -> 3.3 MiB.
- The source table (unchanged mechanism), selective update in this run: 0.20 to 0.38 s on arm P; 3.31 / 4.73 / 0.23 /
  4.83 s on arm C. Applying the tables for all orders: 3.4 s (arm P), 3.7 s (arm C).
- Both tables after an edit on arm C with kept rays: 4.7 / 6.1 / 0.5 / 6.3 s (WL142, evaluated rays: 10.3 to 12.0 s
  when the sphere is edited, 6.2 s for cube_turn).

### 6.5 M3: where the seconds of tracing 2^20 records go (rest pose, smallest of three repetitions)

| Arm | Sender group (records) | Evaluating the sender rays | Reading the kept rays | Tracing | Addressing receivers on sphere / cube / walls (share of the records) |
|---|---|---|---|---|---|
| P | sphere (4.7 M) | 0.008 s | 0.004 s | 0.004 s | 0 / 0.004 s (3.1 %) / 0.015 s (96.2 %) |
| P | cube (1.6 M) | 0.009 s | 0.005 s | 0.003 s | 0.003 s (3.3 %) / 0 / 0.015 s (96.2 %) |
| P | walls (12.6 M) | 0.009 s | 0.005 s | 0.004 s | 0.003 s (6.4 %) / 0.006 s (6.0 %) / 0.014 s (86.1 %) |
| C | sphere (6.3 M) | 0.922 s | 0.004 s | 0.004 s | 0 / 0.006 s (3.1 %) / 0.015 s (96.2 %) |
| C | cube (1.6 M) | 0.044 s | 0.005 s | 0.004 s | 0.054 s (3.3 %) / 0 / 0.015 s (96.2 %) |
| C | walls (12.6 M) | 0.009 s | 0.005 s | 0.004 s | 0.099 s (6.4 %) / 0.006 s (6.0 %) / 0.014 s (86.1 %) |

- Per receiver hit: 1.5 microseconds on the mesh sphere (arm C), 0.04 to 0.07 on the analytic sphere, 0.09 to 0.18
  on the cube (either arm), 0.01 to 0.02 on the walls. The timer resolves about 0.5 ms, so the small entries are
  coarse.
- Sum for arm C: the records that hit the mesh sphere (about 6.4 % of the wall records and 3.3 % of the cube
  records, 0.86 M records) cost about 1.3 s of the 1.67 s that tracing every record takes.

### 6.6 J4: fidelity (H band of the camera against the path-traced reference; RMSE relative to the reference level)

| Arm | Pose | Region | Kept-ray records | Canonical control (WL142) | Two-seed floor | Bound | |
|---|---|---|---|---|---|---|---|
| P | rest | sphere / cube / rest | 1.49 / 1.76 / 1.49 % | 1.51 / 1.81 / 1.49 % | 0.09 / 0.08 / 0.10 % | 1.75 / 2.07 / 1.74 % | holds |
| P | edit | sphere / cube / rest | 1.09 / 1.15 / 1.13 % | 1.08 / 1.19 / 1.15 % | 0.04 / 0.08 / 0.11 % | 1.23 / 1.39 / 1.38 % | holds |
| C | rest | sphere / cube / rest | 1.52 / 1.78 / 1.41 % | 1.55 / 1.82 / 1.41 % | 0.09 / 0.08 / 0.11 % | 1.80 / 2.08 / 1.66 % | holds |
| C | edit | sphere / cube / rest | 1.07 / 1.16 / 1.23 % | 1.07 / 1.22 / 1.24 % | 0.05 / 0.08 / 0.13 % | 1.23 / 1.42 / 1.50 % | holds |

- Flux of the orders 2 to 7 against the control: +0.003 to +0.015 % (bound 1 %).
- The kept-ray units agree with the evaluated-ray units of WL142 to the third digit of every RMSE and bias (for
  example arm C edit: sphere 1.071 / 1.071 %, cube 1.157 / 1.157 %, rest 1.225 / 1.226 %).
- The state at the edit pose is built from the selectively updated tables: 10.0 s on arm C (source and coupling
  update and applying all orders), against 16.0 s for the WL142 unit (full rebuild) and 219.8 s for the canonical
  control; 4.1 s, 4.5 s and 44.5 s on arm P.

## 7. Observation

1. With kept rays the validity rule is as exact as before: every selectively updated table is bitwise the fully
   traced one, in all edits, both seeds, both arms, the chain and the return.
2. The kept ray differs from the evaluated ray by at most 6.4e-8. Fewer than one record in a million gets a
   different receiver; the states differ by at most 3.6e-5, about a thousandth of the records' own two-seed
   difference of b_2 (3.2 %).
3. On the mesh carrier the selective update of the coupling table costs 1.4 to 1.5 s instead of 7.1 to 7.2 s when
   the sphere is edited, and 0.27 s instead of 6.0 s when the cube is edited.
4. Tracing every record of the kept-ray table again costs 1.67 s instead of 7.32 s. So against its own full
   re-trace the selective update saves 11 % to 17 % when the sphere is edited, although it traces 39 % to 55 % of the
   records. The declared cost criterion fails for those three edits. It holds for cube_turn (ratio 0.16, share 0.15).
5. The remaining seconds are receiver addresses on the mesh sphere: 1.5 microseconds per hit, about a hundred times
   the walls' and twenty times the analytic sphere's. Every record that hits the sphere is selected by cause B when
   the sphere moves, so a selective update pays for all of them.
6. The source table on arm C costs 3.3 to 4.8 s per update when the sphere is edited and 0.23 s when the cube is
   edited. It has no sender chart; it was not decomposed here.
7. The first build costs the same with kept rays (7.44 s against 7.33 s); the table is 83 % larger.
8. Fidelity is that of the WL142 record units to three digits.

## 8. Verdicts (mapping of section 3.4)

| Verdict | Outcome |
|---|---|
| V1 exact selective update with kept rays | SUPPORTED (J0, J1, J2, tests) |
| V2 same estimator as the evaluated-ray table | SUPPORTED (J3, J4) |
| V3 on the mesh carrier the cost follows the traced share | NOT SUPPORTED (J5 fails for nudge, sphere_far, both; holds for cube_turn) |
| V4 economics | MEASURED (sections 6.4, 6.5) |

## 9. Interpretation (mine, apart from the verdicts)

- V3 fails as declared, and I knew a development value above the bound before the freeze (section 3.6). The criterion
  asked whether what is left is proportional to what is traced. It is not, because cost per record is far from
  uniform on the mesh carrier: the records that an edit of the mesh object invalidates are the expensive ones.
- What changed is the level, not the proportion: the geometry-side work of the coupling table on the mesh carrier
  fell about five times for sphere edits and twenty times for the cube edit, with identical states up to 4e-5.
- After this batch the cost of a record on the mesh carrier is the receiver address on the curved mesh, for the
  coupling table and, by the same hit counts, very likely for the source table (3.3 to 4.8 s; not decomposed, so
  this is my reading, not a measurement). A record that hits an edited surface must be addressed again; that part
  is not avoidable by a validity rule. Its unit cost belongs to the carrier's inverse map, which this batch did not
  touch.
- For an edit of an object with a cheap address map (the cube: 12 triangles' worth of charts) the selective update
  now follows the traced share closely on both tables (0.5 s together on arm C).
- The 24 bytes per record buy this. At the budget of this fixture the coupling table becomes 3.3 MiB per patch.

## 10. Unresolved and limits

- One fixture, two objects, the budgets of WL142; everything in WL142 section 11 applies unchanged.
- J5 is a ratio of times on one machine; absolute seconds are indicative. The source table was not decomposed.
- The address-to-ray map is assumed rigid with the object. A change of the partition or a non-rigid edit would need
  the kept rays evaluated again; no check beyond the address layout exists for that.
- Kept rays are float32. Whether that rounding matters at grazing angles or at scene scales far from this room was
  not measured.
- The receiver address on mesh charts (1.5 microseconds per hit here) was measured, not analysed.
- The value update (applying the tables, 3.4 to 3.7 s) is a full recomputation, as in WL142.

## 11. Architecture verdict and reproducibility

- Nothing is adopted. The canonical coupling, the Global generator, the response and the central documents are
  unchanged. `rays="stored"` is an option of a candidate mechanism; its default is off.
- No successor is authorised by this record.
- Reproduce: at 6babd58b, `bash experiments/coflo142a/run_all.sh <raw> <package>` with the stored units of WL142 in
  `results/coflo142/primary/units` (E0 copies them; hashes in `<raw>/control.json`). Seeds: record seeds 142001 and
  142002, coupling seed = record seed + 7, response compile seed 142900, camera seed 141100.
- Package: `evaluation/142A` (figures 01 and 02: camera images of every edit; 03 to 05: seconds; 06 to 09: transport
  against the path-traced reference).

## 12. Corrections to sections 6 and 9 (appended 2026-12-24, after the results commit afff6d74)

- Section 6.4, first bullet: the ratios of arm P are 0.02 to 0.08 above the bound that arm C has (not 0.03 to 0.08).
- Section 9, fourth bullet: "12 triangles' worth of charts" was loose. The facts are: the mesh cube has 8 vertices and
  12 triangles, the mesh sphere 10,242 vertices and 20,480 triangles (icosphere level 5); both use the WL141
  candidate chart (`chart="linear"`, `frame="object"`, `sweep="tilt"`). A receiver address costs 0.09 to 0.18
  microseconds per hit on the cube and 1.5 on the sphere. Why the sphere's costs more was not analysed.
