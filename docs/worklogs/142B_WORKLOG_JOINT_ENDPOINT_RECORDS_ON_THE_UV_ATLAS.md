# WL142B (provisional number) — Joint endpoint records on the UV atlas and an asset mesh: does the mechanism of WL142 / WL142A depend on the partition?

Append-only record. Sections are added in order; earlier sections are not rewritten.

## 0. Start

- Date: 2026-12-24 (work began about 08:20 local time, after the results of WL142A were committed).
- Authority: owner message of 2026-12-24, about 04:15: after the WL141A chain, do not wait for review or approval; until
  11:00 decide by my own judgment the next step that the roadmap needs and carry it out; no questions, the owner is
  asleep. This go-ahead covers this morning's work only. It does not cover a push, adoption into the central documents,
  a server or a successor.
- Number: 142B is my proposal: a dependent follow-up of WL142 and WL142A (same mechanism and criteria on another
  carrier and mesh). The owner decides the classification.
- Worktree `C:/Projects/ReST-GI_wt141`, branch `Canonical_CoFLO`, on top of e8224386 (WL142A corrections).
- Machine: the local PC only (RTX 5080 16 GB, Windows 11), Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3 `cuda_ad_rgb`
  (`.venv-cu128`). No server.
- Files: new files under `experiments/coflo142b/` only. No file of `coflo/` or `tests/` changes. The harnesses of
  WL141, WL141A, WL142 and WL142A are imported, not edited.

## 1. Why this step, and its scope

Roadmap gate 2 starts "with a qualified carrier". Two carriers for mesh surfaces await the owner's decision: the grid
partition of WL141 and the UV-informed atlas of WL141A. WL142 argued that its question does not depend on which one
is chosen and then measured the records on the analytic carrier and on the grid partition only, with an icosphere.
WL142A did the same. Three things in those results rest on properties that were not measured on the atlas or on an
asset mesh:

- the bitwise equality of a selectively updated table with the fully traced one needs `carrier.address` and
  `carrier.rays` to return the same value for a record whether it is evaluated in a batch of all records or of a
  subset. The atlas has its own address code (charts, packed patches, seams);
- the kept ray of WL142A assumes that the ray of an address is attached rigidly to its object, on every chart type;
- the record estimator's fidelity (WL142 K4) depends on the lattice measure of the carrier's patches, which the atlas
  defines differently from the grid.

So before gate 2 can be called independent of the gate 1 decision, the same criteria have to hold on the atlas:

> Do the validity rule, the kept sender rays and the record estimator hold on the UV atlas of WL141A, on an asset mesh
> with texture coordinates, as they do on the grid partition?

Scope: the cushion room of WL141A (`run_room.py`, room `cushion`: a cushion of the LR3 scene, 50,844 vertices and
65,472 triangles with the asset's texture coordinates, and the cube), the two partitions C (grid, WL141 candidate) and
U (atlas, WL141A candidate) at the room's patch size, the mechanism of WL142 / WL142A unchanged. No change to the
canonical coupling, the generator or the response. Nothing here chooses between the partitions and nothing is adopted.

## 2. What is taken from where

- Records, validity rule, kept rays: `coflo/transport/records.py` at e8224386, unchanged.
- State build from the records, comparisons, host parking, memory guard: `lib142`, `guard142.py` (WL142), unchanged.
- Room, meshes, patch sizes, arm options: `run_room.room("cushion")`, `lib141a.CANDIDATE`, `lib141a.ATLAS` (WL141A),
  unchanged. Patch size 0.125 on the cushion, 0.35 on the cube, 0.5 on the walls.
- Fixture: `lib142b.Fixture`, the WL141 fixture with the room's meshes; the mesh carrier is constructed at the rest
  pose and moved by `set_pose`; the response is compiled once at rest from the seeded stream of WL142 (seed 142900)
  and used at every pose.
- References and canonical control: `scene141.reference_bands` and `scene141.unit` (WL141), unchanged, on this
  fixture. The stored units of WL141A are not used: they exist at rest only and carry another response instance
  (WL142 section 8, item 7).

## 3. Primary protocol (declared before the confirmatory runs)

### 3.1 Poses and edits

Rest: the room of WL141A (cushion at (-0.35, -0.2, 0.8), cube at its WL141 rest pose). Edits, each from rest:

| Edit | Cushion | Cube |
|---|---|---|
| nudge | shifted by (0.10, 0.05, 0) | rest |
| far | turned by 1.9 rad about (2, -1, 1) and moved to (-0.6, 0.3, 1.1) | rest |
| cube_turn | rest | turned to 1.1 rad about z, in place |
| both | as in "far" | the WL141 edit pose of the cube |

Chain of consecutive edits: rest - nudge - far - both.

### 3.2 Budgets and seeds

Those of WL142: coupling records 1,024 per (patch, bin) on average, source records 8 launches of 2^22, depth 8, record
seeds 142001 and 142002 (coupling seed = record seed + 7), camera 256 x 256, 256 spp, 4 passes for the units and 1
pass for the images, camera seed 141100. Canonical control: 32 launches of 2^22 packets per stage, state seeds 141001
and 141002. References: 4,096 spp, seeds 141200 and 141201, at rest and at "both".

### 3.3 Experiments

- T: the focused tests of WL142A (`experiments/coflo142a/run_regression.py`: records, carrier contract, surfaces,
  mesh carrier).
- E1, per arm (U, then C) and record seed (`run_edit_b.py`): at rest the source table and two coupling tables with
  the same addresses (sender rays evaluated from the addresses; sender rays kept). For every edit, from the rest
  tables: selective update of the source table and of the kept-ray table; states s, b_1, b_2, R; every record of both
  again at the edited state and the states from them; selective update and full rebuild of the evaluated-ray table
  and the states from it; return to rest by a second selective update. Then the chain, an update without a pose
  change (all three tables), and at "both" a kept-ray table started at the edited pose. Units `SU` / `SC` at rest and
  at "both" (the latter from the selectively updated tables). Camera images of every edit for the first seed.
- E2 (`run_cost_b.py`): per arm at rest, per sender group (cushion, cube, walls), seconds per 2^20 records of
  evaluating the sender rays, reading the kept rays, tracing, and addressing the receivers by receiver group.
- E3, E4 (`run_control_b.py`): references at rest and at "both"; canonical control units `KU` / `KC` at rest and at
  "both", two state seeds each.

### 3.4 Criteria (per arm; "all" = both arms)

- B0: an update without a pose change traces no record (source, kept-ray and evaluated-ray tables, both seeds).
- B1 (soundness of the validity rule): for every edit and seed, no record of a selectively updated table differs
  from the same table traced in full at the edited state, for the source table, the kept-ray coupling table and the
  evaluated-ray coupling table ("differs" as in WL142 K1: different validity, or receiver points more than 1e-4
  apart); no kept record differs; the same for source and kept-ray tables at the end of the chain against the full
  tables of "both" and after the return against the rest tables. Reported: the count of bitwise identical records.
- B2: for every edit and seed, each of s, b_1, b_2, R from the selectively updated source and kept-ray tables equals
  the one from the fully traced tables within a relative L2 of 1e-6.
- B3 (the kept ray is the address's ray): at rest and at "both" the largest difference between kept and evaluated
  sender rays is at most 1e-5 (origin in world units, and direction); at rest and for every edit the share of
  records whose receiver differs between the kept-ray table and the evaluated-ray table is at most 1e-4; every state
  from the kept-ray table is within a relative L2 of 1e-3 of the state from the evaluated-ray table. (The bounds of
  WL142A J3.)
- B4 (estimator and fidelity): with WL141's transport criterion unchanged, at rest and at "both", for the regions
  cushion, cube and rest of the image: RMSE of the H band (readout R) of the record state against the reference
  <= 1.10 x the canonical control's RMSE + the record state's own two-seed difference; every flux order 2 .. 7 within
  1 % of the control's.
- tests: all tests of T pass.

Measurements (reported, no threshold): shares by cause, traced and changed, per table; seconds of first build, full
re-trace, validity test and tracing for the three tables; table bytes; the decomposition of E2; change of the
transport values on stationary patches (the measure of WL142 M3).

### 3.5 Verdicts (mapping fixed here)

| Verdict | Statement | Holds when |
|---|---|---|
| V1 | The validity rule is sound on both partitions of the asset mesh, for source and coupling tables, with evaluated and with kept sender rays; states from selectively updated tables equal the full rebuild's | B0, B1, B2 for both arms, and the tests (reported per arm as V1_C and V1_U) |
| V2 | The kept sender ray is the address's ray on both partitions | B3 for both arms |
| V3 | The record estimator keeps the fidelity of the canonical coupling on both partitions, at rest and after the edit | B4 for both arms |
| V4 | Economics | measured only |

V1, V2 and V3 are SUPPORTED or NOT SUPPORTED. No verdict compares the partitions as candidates for gate 1, adopts
anything, or says anything about the Global generator, learned response, dielectric or medium domains or scene scale.

### 3.6 Execution

One chain, `experiments/coflo142b/run_all.sh <raw> <package>`, one GPU process of this batch at a time on the local
RTX 5080, the GPU steps under WL142's `guard142.py`; order T, E1 (U), E1 (C), E2, E3, E4 (U), E4 (C), analysis,
report. Raw output `results/coflo142b/primary`, reviewer package `evaluation/142B`. The chain stops at the first step
that fails. Seconds are indicative (one machine, shared with other sessions); no criterion depends on a time.

### 3.7 Development notes (before the freeze)

- Poses checked with a low-sample render (`results/coflo142b/dev0/poses.png`): both objects are inside the room and
  in the camera's view at every pose; the carrier identity is the same at every pose and the compiled response
  differs by 1.2e-7 at most between poses (as in WL142).
- Probe at full scale with a development seed (record seed 142901; `results/coflo142b/dev1`; not a primary seed):
  arm U, one seed, 538 s. Development values, not results: in all four edits the selectively updated source,
  kept-ray and evaluated-ray tables had no record different from the fully traced ones; kept and evaluated rays gave
  7 to 10 different receivers of 19.1 M records and states within 3.2e-5. Evaluating the sender rays of the atlas arm
  from the addresses takes 18.6 s of a 19.8 s build.
- Arm C was run once at a reduced budget (64 records per address, one source launch of 2^20, 32 spp) to check its
  code path; the references (64 spp) and the canonical control (2 launches, 1 pass) likewise for arm U; E2 for both
  arms; analysis and report on these outputs (`results/coflo142b/dev1/pkg`).
- Expected chain: about 70 minutes (E1 about 18 and 15 minutes, E4 about 15 minutes per arm).
- No criterion or threshold was changed after the probe.

## 4. Amendment 1 (declared 2026-12-24 09:00, while the primary chain runs; recorded before its own run)

**What was found.** Sections 0 to 3 and the frozen report text describe arm U as "the UV atlas of WL141A" on "an asset
mesh with texture coordinates". On the cushion the atlas does not use those coordinates: WL141A measured the chart
kinds of arm U on the cushion as 99.8 % of the area in geometry charts and 0.2 % in a UV-axis chart, because the
asset's unwrap is rejected as fragments (worklog 141A, line 995). The partition and its code path are the atlas's, so
the primary arm U is the WL141A candidate as it behaves on this asset, but it exercises the atlas's geometry charts,
not charts taken from texture coordinates. The frozen wording does not say that. Nothing of the primary protocol,
its criteria, or its verdict mapping is changed by this amendment.

**What is added.** One extra arm X, run after the primary chain ends, the same code (`run_edit_b.py`) through the
wrapper `experiments/coflo142b/run_uv_object.py`:

- Object: a latitude-longitude UV sphere (`controls141a.uv_sphere(0.3, 64, 128)`, 16,128 triangles, with its own
  texture coordinates) in the cushion's place, patch size 0.125, the cube unchanged, partition = the atlas
  (`lib141a.ATLAS`). A CPU check of the atlas on this mesh before this declaration: 86 patches, 96.4 % of the area in
  `uv_part` charts, 3.6 % in geometry charts. The run writes the chart kinds of both objects to `charts.json`.
- Poses: rest (-0.35, -0.2, 0.8), no rotation; nudge = shift by (0.10, 0.05, 0); far = rotation 1.9 about (2, -1, 1)
  and position (-0.6, 0.3, 1.1); cube poses as in section 3.1. Edits, chain, budgets and record seeds as in sections
  3.1 and 3.2 (E1 only).
- Criteria: B0, B1, B2 and B3 of section 3.4, evaluated by `analyze142b.arm` unchanged. Reported as two items beside
  the frozen verdicts: X1 (B0, B1, B2 hold) and X2 (B3 holds), each SUPPORTED or NOT SUPPORTED. They do not enter V1
  to V3. No fidelity units (B4), no cost decomposition (E2), no reference and no canonical control are built for arm X;
  the tests are not repeated.
- A probe at a reduced budget (development seed) checks the wrapper's code path before the full run.
- Output: raw `results/coflo142b/amend1`; reviewer files `09_edits_X.png`, `amendment1.html`, `amendment1.pdf`,
  `amendment1_summary.json` added to `evaluation/142B` by `experiments/coflo142b/report_amend1.py`, with the manifest
  updated. The primary files of the package are not regenerated.

**What was known when this was written.** The primary chain had finished the tests and E1 for arm U (rows read: no
different record in any edit) and was running E1 for arm C. No output of arm X existed; `run_uv_object.py` had only
been compiled.

**Why.** The question of this batch is whether the mechanism depends on the partition. The atlas has two kinds of
charts; the primary object covers one of them. Without arm X a statement about "the UV atlas" would rest on geometry
charts alone.

## 5. Diagnostic added during the run (declared 2026-12-24 09:14, before its run; not part of the frozen protocol)

**What was seen.** E1 for arm C finished at 09:11:33 (exit 0). Its log rows show, for record seed 142002, one record of
the 21,102,592 coupling records that the selective update kept (did not trace again) and that differs from the full
re-trace, in the edits `nudge` and `far` (in the kept-ray table and in the evaluated-ray table; relative L2 of the
state R 1.8e-6), and none in `cube_turn` and `both`; none for record seed 142001; none for arm U. By the frozen
criteria this fails B1 and B2 for arm C (a kept record that differs; a state difference above 1e-6). The frozen
criteria, thresholds and verdict mapping stay as written; the analysis step of the chain evaluates them.

**What is added.** `experiments/coflo142b/diagnose_kept.py` and its chain `run_diag1.sh`, run after the primary chain
ends and before Amendment 1 (the order of the two is changed for that reason; the amendment's content is unchanged).
For the cases C / 142002 / nudge and C / 142002 / far it builds the two coupling tables again (no source table, no
states), finds the differing records and writes, for each: the sender, the ray, the receiver endpoint in the rest
table, in the selectively updated table and in the fully re-traced table, the inputs of the validity test (slab
distances to the padded box of the moved object), the clearance of the segment from the moved object's vertices at
rest and at the edit, and the same record traced again alone and inside a block of 8,192 neighbours in the rest
scene, in a second instance of the rest scene and in the edited scene. A small check of the script (8 records per
address, one arbitrary record) runs first. Output `results/coflo142b/diag1`. This is a measurement after the fact; it
changes no verdict.

## 6. Amendment 2 (declared 2026-12-24 09:46, after the primary chain ended; report layout only)

The primary chain ended at 09:43:36 and wrote the package. Looking at its figures: in `05` to `08` the title is
longer than the figure and is cut off, and the labels of the colour bar are cut at the right edge (in `01`, `02` and
`05` to `08`). The data and the scales are as intended. `report142b.py` is frozen, so the correction is made by the
amendment's report script: `report_amend1.py` draws figures 01, 02 and 05 to 08 again from the same raw data with
the same functions and scales, saved to their full extent and with the title of 05 to 08 on two lines, and prints
`index.pdf` again from the unchanged `index.html`. The manifest records the new hashes and names the redrawn files.
No number, criterion or verdict is involved.

## 7. Execution record (primary chain)

- Freeze commit 93716cca (on e8224386). Not pushed.
- One chain, started 08:35:50 and ended 09:43:36 at 93716cca with a clean tree, steps in order: T (6 s, 42 of 42
  tests), E1 arm U (16.9 min), E1 arm C (18.8 min), E2 (1.2 min), E3 (3.0 min), E4 arm U (12.3 min), E4 arm C
  (15.5 min), analysis, report. No step was repeated and the guard stopped nothing. Largest commit of one process
  20.7 GB (E1 arm C), least commit left to the system 22.9 GB, largest GPU memory of one step 7.6 GB.
- While the chain ran, the commits 5713ee24 and 93b4d269 (Amendment 1: section 4 and its scripts) and 6edd1090
  (diagnostic: section 5 and its scripts) were added to the branch. They add files and worklog text only; no file of
  the freeze differs between 93716cca and those commits. 8f1b930f (Amendment 2, section 6) followed after the chain.
- Raw output `results/coflo142b/primary` (not tracked); reviewer package `evaluation/142B`.
- The estimate of section 3.7 (about 70 minutes) was met (67.8 min).

## 8. Implementation facts and checks

- This batch changes nothing under `coflo/`. The records, the validity rule and the kept rays are the code of WL142
  and WL142A; the partitions are the candidates of WL141 and WL141A.
- Arm C has 322 patches (cushion 106, cube 24, walls 192), 21,102,592 coupling records; arm U has 291 patches
  (cushion 75, cube 24, walls 192), 19,070,976 coupling records; both 33,554,432 source records.
- The source table does not depend on the partition for what it selects: in all 8 edit rows the number of source
  records traced again is the same in both arms (for example nudge, seed 142001: 1,220,653 in both).
- B0: an update with no pose change traces 0 records in all three tables, both arms, both seeds.
- Kept-ray and evaluated-ray tables select the same records up to one: in 2 of 16 rows (arm U) the traced counts
  differ by 1.
- A kept-ray table built fresh at the pose "both" against the selectively updated one: arm C 21,102,592 identical
  (seed 142001) and 21,102,591 identical + 1 same point (seed 142002); arm U all identical in both seeds.

## 9. Measurement (primary)

### 9.1 Criteria

| Criterion | Arm C (grid) | Arm U (atlas) |
|---|---|---|
| Tests | 42 of 42 | (same run) |
| B0 no edit, nothing traced | holds | holds |
| B1 selective = full for every table, return to rest, chain | **does not hold** | holds |
| B2 states of selective and full tables within 1e-6 | **does not hold** | holds |
| B3 kept ray = evaluated ray | holds | holds |
| B4 fidelity of the record state against the canonical control | holds | holds |

### 9.2 B1 and B2

Counts are identical / same point / different records of the selectively updated table against the full re-trace.
"Kept different" counts the records the validity rule did not select and that differ (source, kept-ray coupling,
evaluated-ray coupling).

| Arm | Edit | Seed | Source traced again | Source | Coupling traced again | Coupling, kept rays | Coupling, evaluated rays | Kept different | Largest relative L2 of a state | B1 | B2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C | nudge | 142001 | 3.6 % | 33,554,432 / 0 / 0 | 34.5 % | 21,102,592 / 0 / 0 | 21,102,592 / 0 / 0 | 0, 0, 0 | 7.0e-08 | holds | holds |
| C | nudge | 142002 | 3.6 % | 33,554,432 / 0 / 0 | 34.5 % | 21,102,591 / 0 / **1** | 21,102,591 / 0 / **1** | 0, **1**, **1** | **1.8e-06** | no | no |
| C | far | 142001 | 4.3 % | 33,554,432 / 0 / 0 | 34.7 % | 21,102,592 / 0 / 0 | 21,102,592 / 0 / 0 | 0, 0, 0 | 6.7e-08 | holds | holds |
| C | far | 142002 | 4.3 % | 33,554,432 / 0 / 0 | 34.7 % | 21,102,591 / 0 / **1** | 21,102,591 / 0 / **1** | 0, **1**, **1** | **1.8e-06** | no | no |
| C | cube_turn | 142001 | 7.2 % | 33,554,432 / 0 / 0 | 15.6 % | 21,102,592 / 0 / 0 | 21,102,592 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |
| C | cube_turn | 142002 | 7.2 % | 33,554,432 / 0 / 0 | 15.6 % | 21,102,592 / 0 / 0 | 21,102,592 / 0 / 0 | 0, 0, 0 | 6.9e-08 | holds | holds |
| C | both | 142001 | 17.8 % | 33,554,432 / 0 / 0 | 51.1 % | 21,102,592 / 0 / 0 | 21,102,592 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |
| C | both | 142002 | 17.8 % | 33,554,432 / 0 / 0 | 51.1 % | 21,102,592 / 0 / 0 | 21,102,592 / 0 / 0 | 0, 0, 0 | 6.7e-08 | holds | holds |
| U | nudge | 142001 | 3.6 % | 33,554,432 / 0 / 0 | 27.6 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |
| U | nudge | 142002 | 3.6 % | 33,554,432 / 0 / 0 | 27.6 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 7.0e-08 | holds | holds |
| U | far | 142001 | 4.3 % | 33,554,432 / 0 / 0 | 27.7 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |
| U | far | 142002 | 4.3 % | 33,554,432 / 0 / 0 | 27.7 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |
| U | cube_turn | 142001 | 7.2 % | 33,554,432 / 0 / 0 | 16.1 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |
| U | cube_turn | 142002 | 7.2 % | 33,554,432 / 0 / 0 | 16.1 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |
| U | both | 142001 | 17.8 % | 33,554,432 / 0 / 0 | 45.9 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 6.7e-08 | holds | holds |
| U | both | 142002 | 17.8 % | 33,554,432 / 0 / 0 | 45.9 % | 19,070,976 / 0 / 0 | 19,070,976 / 0 / 0 | 0, 0, 0 | 6.8e-08 | holds | holds |

Return to rest: 0 different records for source and coupling in all 16 rows (the tables equal the rest tables
record for record). Chain rest - nudge - far - both against the full tables at "both": 0 different for source and
coupling, both arms, both seeds.

In the two rows that fail, the states differ as follows (relative L2, selective against full): s 7e-08, b1 4e-08,
b2 1.5e-07, R 1.8e-06.

### 9.3 B3: kept ray against evaluated ray

Largest difference of a ray: origin 4.5e-08 world units, direction 4.7e-08 (both arms; measured at rest and at
"both"). Receivers that differ between the kept-ray and the evaluated-ray table: 6 to 11 of 21,102,592 (arm C) and
5 to 7 of 19,070,976 (arm U) over the five poses and two seeds (share at most 5.2e-07; bound 1e-4). States of the
two tables: relative L2 at most 1.5e-05 (arm C) and 1.3e-05 (arm U); bound 1e-3.

### 9.4 Seconds of the record tables (mean of the two record seeds; test / tracing / full rebuild)

| Arm | Edit | Source traced | Source s | Coupling traced | Coupling, evaluated rays s | Coupling, kept rays s | Kept rays: selective / full |
|---|---|---|---|---|---|---|---|
| C | nudge | 3.6 % | 0.10 / 3.84 / 4.31 | 34.5 % | 0.21 / 20.39 / 21.16 | 0.07 / 1.22 / 1.64 | 0.78 |
| C | far | 4.3 % | 0.09 / 2.91 / 3.41 | 34.7 % | 0.21 / 20.38 / 21.15 | 0.07 / 1.19 / 1.63 | 0.78 |
| C | cube_turn | 7.2 % | 0.09 / 0.13 / 4.15 | 15.6 % | 18.61 / 1.78 / 21.18 | 0.09 / 0.22 / 1.65 | 0.19 |
| C | both | 17.8 % | 0.12 / 3.04 / 3.44 | 51.1 % | 0.15 / 20.60 / 21.18 | 0.06 / 1.34 / 1.64 | 0.86 |
| U | nudge | 3.6 % | 0.10 / 2.34 / 2.80 | 27.6 % | 0.21 / 19.40 / 19.76 | 0.07 / 0.86 / 1.26 | 0.75 |
| U | far | 4.3 % | 0.15 / 2.37 / 2.80 | 27.7 % | 0.21 / 19.37 / 19.73 | 0.07 / 0.84 / 1.23 | 0.74 |
| U | cube_turn | 7.2 % | 0.15 / 0.13 / 2.67 | 16.1 % | 17.72 / 1.69 / 19.77 | 0.08 / 0.19 / 1.25 | 0.22 |
| U | both | 17.8 % | 0.18 / 2.47 / 2.82 | 45.9 % | 0.14 / 19.57 / 19.75 | 0.07 / 0.96 / 1.23 | 0.84 |

First build of the coupling table: evaluated rays 21.2 s (C) and 19.8 s (U); kept rays 21.3 s and 19.9 s, of which
19.7 s and 18.6 s evaluate and keep the rays; every record again with kept rays 1.66 s and 1.25 s. Source table
4.2 s (C) and 2.7 s (U). Applying the tables to a state (depth 8) 3.8 s and 3.5 s. Table sizes: source 1,312 MiB;
coupling 584 MiB (C) and 527 MiB (U) with evaluated rays, 1,067 MiB and 964 MiB with kept rays.

### 9.5 E2: where the seconds of 2^20 records go (rest pose)

| Arm | Sender group | Records of the group | Evaluating the rays from the addresses s | Reading kept rays s | Tracing s | Receiver address: on the cushion (hits; per hit) | on the cube | on the walls |
|---|---|---|---|---|---|---|---|---|
| C | cushion | 6,946,816 | 3.160 | 0.004 | 0.003 | 0.029 s (3,458; 8.4 us) | 0.006 s (51,135; 0.12 us) | 0.015 s (984,252; 0.01 us) |
| C | cube | 1,572,864 | 0.045 | 0.005 | 0.004 | 0.068 s (7,526; 9.0 us) | none | 0.015 s (1,035,498; 0.01 us) |
| C | walls | 12,582,912 | 0.009 | 0.005 | 0.004 | 0.084 s (9,007; 9.3 us) | 0.006 s (64,873; 0.09 us) | 0.014 s (959,256; 0.01 us) |
| U | cushion | 4,915,200 | 4.190 | 0.004 | 0.003 | 0.019 s (2,918; 6.5 us) | 0.006 s (42,629; 0.14 us) | 0.015 s (990,081; 0.01 us) |
| U | cube | 1,572,864 | 0.046 | 0.005 | 0.003 | 0.053 s (7,501; 7.1 us) | none | 0.016 s (1,035,510; 0.01 us) |
| U | walls | 12,582,912 | 0.009 | 0.005 | 0.004 | 0.058 s (9,076; 6.4 us) | 0.006 s (64,916; 0.09 us) | 0.014 s (959,074; 0.01 us) |

### 9.6 B4: fidelity (H band of the camera against the path-traced reference; RMSE relative to the reference level)

| Arm | Pose | Region | Records (kept rays) | Canonical control | Floor (reference seeds) | Bound | Holds |
|---|---|---|---|---|---|---|---|
| C | rest | cushion | 1.22 % | 1.25 % | 0.05 % | 1.43 % | yes |
| C | rest | cube | 1.51 % | 1.55 % | 0.08 % | 1.79 % | yes |
| C | rest | rest of the image | 1.30 % | 1.30 % | 0.13 % | 1.56 % | yes |
| C | edit | cushion | 0.83 % | 0.88 % | 0.05 % | 1.02 % | yes |
| C | edit | cube | 1.19 % | 1.21 % | 0.08 % | 1.40 % | yes |
| C | edit | rest of the image | 1.14 % | 1.15 % | 0.21 % | 1.47 % | yes |
| U | rest | cushion | 1.25 % | 1.26 % | 0.10 % | 1.49 % | yes |
| U | rest | cube | 1.65 % | 1.66 % | 0.22 % | 2.05 % | yes |
| U | rest | rest of the image | 1.31 % | 1.31 % | 0.11 % | 1.55 % | yes |
| U | edit | cushion | 0.88 % | 0.89 % | 0.05 % | 1.02 % | yes |
| U | edit | cube | 1.17 % | 1.17 % | 0.08 % | 1.37 % | yes |
| U | edit | rest of the image | 1.16 % | 1.14 % | 0.15 % | 1.40 % | yes |

Flux of the record state against the control: +0.012 to +0.015 % (arm C) and -0.006 to +0.002 % (arm U); bound
1 %. The edit state of the records comes from the selectively updated tables. Seconds of the state: canonical
control 203 s / 191 s (C, rest / edit) and 155 s / 151 s (U); records 29.4 s at rest and 8.4 s after the edit (C),
26.1 s and 7.1 s (U) (source and coupling tables with kept rays plus applying them; the edit figure is the selective
update plus applying).

### 9.7 How much of the state an edit changes (first record seed; share of the stationary patches whose value
changes by more than 1 %, and the relative change of the whole state)

| Arm | Edit | s (incident) | b2 | R | whole s | whole b2 | whole R |
|---|---|---|---|---|---|---|---|
| C | nudge | 3.2 % | 38.9 % | 6.5 % | 1.65 % | 0.79 % | 0.49 % |
| C | far | 6.0 % | 76.9 % | 59.7 % | 5.11 % | 2.58 % | 1.46 % |
| C | cube_turn | 4.7 % | 42.6 % | 28.2 % | 7.90 % | 2.28 % | 1.72 % |
| C | both | 17.2 % | 100.0 % | 97.9 % | 20.83 % | 10.98 % | 7.12 % |
| U | nudge | 3.2 % | 33.3 % | 3.2 % | 1.68 % | 0.79 % | 0.49 % |
| U | far | 6.0 % | 71.8 % | 56.9 % | 5.11 % | 2.58 % | 1.46 % |
| U | cube_turn | 5.2 % | 44.2 % | 26.6 % | 7.90 % | 2.27 % | 1.71 % |
| U | both | 16.7 % | 100.0 % | 97.4 % | 20.83 % | 10.99 % | 7.12 % |

## 10. Observation (primary)

- On the atlas arm every selectively updated table equals its full re-trace record for record, in all four edits,
  both seeds, the return to rest and the chain; states agree to 7e-08.
- On the grid arm the same holds in 6 of 8 edit rows, in the return to rest and in the chain. In the two edits of
  seed 142002 that move only the cushion, one coupling record of 21,102,592 that the validity rule kept differs from
  the full re-trace, in the kept-ray table and in the evaluated-ray table alike; the state R then differs by
  1.8e-06 (relative L2). Section 12 says what that record is.
- The kept ray is the address's ray on both partitions (4.7e-08 at most); the receivers that differ between the two
  tables are 5 to 11 per table, the level WL142A reported on the icosphere (2 to 12).
- The record state keeps the fidelity of the canonical control on both partitions, at rest and after the edit
  (differences of 0.00 to 0.05 percentage points of RMSE, each below its bound).
- Evaluating sender rays from addresses on the cushion costs 3.2 us (grid) and 4.2 us (atlas) per record and is 92 to
  94 % of the first coupling build; with kept rays a full re-trace of the coupling table takes 1.66 s (grid) and 1.25 s
  (atlas). The receiver address of a hit on the cushion costs 8.4 to 9.3 us (grid) and 6.4 to 7.1 us (atlas); on the
  cube 0.09 to 0.14 us; on the walls 0.01 us.
- An edit that moves only the cushion re-traces 27.6 to 34.7 % of the coupling records (25.8 to 32.9 % because the
  sender is on the cushion) and takes 0.74 to 0.78 of a full re-trace with kept rays; the cube turned in place
  re-traces 15.6 to 16.1 % and takes 0.19 to 0.22.

## 11. Verdicts (mapping of section 3.5, evaluated by the analysis step of the chain)

| Verdict | Outcome |
|---|---|
| V1 validity rule sound on both partitions, states equal | **NOT SUPPORTED** (B1 and B2 do not hold for arm C) |
| V1_C (grid partition) | **NOT SUPPORTED** |
| V1_U (atlas) | SUPPORTED |
| V2 kept ray is the address's ray on both partitions | SUPPORTED |
| V3 record estimator keeps the canonical fidelity on both partitions | SUPPORTED |
| V4 economics | MEASURED |

The verdicts are those of the frozen mapping. Nothing was changed after the results were read.

## 12. Diagnostic result: the kept record that differs (measurement after the fact; changes no verdict)

Run: `run_diag1.sh`, 09:43:47 to 09:49:28 at 6edd1090 (check of the script, then the cases C / 142002 / nudge and
C / 142002 / far; output `results/coflo142b/diag1/kept_C_142002_<edit>.json`). After reading its output I wrote
and ran a second, small script, `diagnose_ray.py` (09:50; not declared beforehand): it traces the one ray in the
scenes rest, nudge, far, cube_turn and both and prints what the tracer returns
(`results/coflo142b/diag1/ray_kept_C_142002_nudge.json`).

Facts:

- The difference reproduces. In both cases, and in both tables (kept rays, evaluated rays), exactly one record
  differs, the same one: record 13,965,086. Counts of the validity rule as in the primary run (nudge: A 6,946,816,
  B 119,418, C 221,294).
- The record: sender on the floor (patch 213), origin (1.428, -0.075, 0), direction (-0.618, -0.652, 0.439). In the
  rest scene it ends on the cube at distance 0.3288242, point (1.2250, -0.2894, 0.1445), receiver patch 70 of the
  cube with first patch coordinate 4.5e-08.
- The cushion is not near the ray: the smallest distance from the segment to a vertex of the cushion is 1.53 world
  units at rest, 1.45 after the nudge and 1.85 at the far pose. The validity test's result (the segment does not
  meet the padded box of the cushion) is geometrically right.
- In the scenes where the cushion has moved, the same ray gives the same surface (the cube) at the same distance
  (0.3288241922855377 in every scene) but no receiver address.
- What the tracer returns for that ray: in the rest scene triangle 3 of the cube, barycentric coordinate 1.6e-09
  (on the triangle's edge), cosine to the ray 0.855 (front). In the scenes nudge and far triangle 4 of the cube, the
  triangle of the neighbouring cube face that shares that edge (a vertical edge of the cube at
  (1.22495, -0.28935, z)), cosine -0.276 (back), so the hit is not a front hit and gets no address. In cube_turn and
  both the cube itself moves, the record is traced again by the rule, and it ends on the front wall.
- The result does not depend on how the ray is batched or on the scene object: traced alone or inside a block of
  8,192 neighbours, in the rest scene or in a second instance of the rest scene, it gives the rest result; in the
  edited scene, alone or in a block, the other one.

So the record that differs is a ray through an edge shared by two triangles of an object that did not move; at the
same distance the tracer reports one triangle in the rest scene and the other in the scene with the cushion
elsewhere. Neither the sender (floor) nor the receiver (cube) belongs to the surface whose partition differs
between the arms; floor and cube have the same patches in arm C and arm U (36 and 24).

Exposure in this batch: arm C 8 edit rows of 21.1 M coupling records and arm U 8 rows of 19.1 M (each for two
tables), plus 16 rows of 33.6 M source records; 2 rows show the one record. WL142 and WL142A (32 edit rows with
18.9 M / 20.4 M coupling records) showed none.

Seconds in these diagnostic files are not comparable with the primary run: the amendment run shared the GPU
(section 13).

## 13. Amendment 1 result (arm X; beside the frozen verdicts)

### 13.1 Execution record, with an error of mine

- Chain `run_amend1.sh`: started 09:43:46 (recorded revision 6edd1090; the files it runs are those of 5713ee24 and
  93b4d269), probe 09:43:47 to 09:45:38 (development seed 142901, reduced budget; no table differed), arm X at full
  scale 09:45:38 to 09:56:53 (11.3 min), report 09:56:53 to 09:57:03 with the report script as of 8f1b930f. The
  guard stopped nothing; largest commit of the process 20.9 GB.
- **Error.** The diagnostic (section 12) was meant to run before the amendment, one GPU process at a time. At 09:12
  I stopped the amendment's waiting chain to re-launch it behind the diagnostic; the stop ended the launcher but not
  the script's own process. That first waiter started the amendment when the primary chain ended, at the same time
  as the diagnostic. Two GPU processes of this batch ran together from 09:43:47 to 09:49:28, and the single-ray
  script again for 20 s around 09:50:30. I saw it at 09:48 and stopped the second waiter before it started a second
  copy of the run. The primary chain had ended and is not affected.
- Consequences: the seconds of arm X for record seed 142001 (09:45:38 to about 09:53) and of the diagnostic were
  taken on a shared GPU (first build with evaluated rays 15.4 s for seed 142001 against 6.35 s for seed 142002).
  The least commit left to the system fell to 12.3 GB. The record tables, counts and states do not depend on a time.
  After the run I changed the amendment's report script to take the seconds from seed 142002 alone and ran it again
  (09:59); the summary keeps both seeds' numbers.

### 13.2 Measurement

Chart kinds of the atlas (share of the object's area; `results/coflo142b/amend1/charts.json`):

| Object | Triangles | Patches | uv_part | uv_axis | geometry |
|---|---|---|---|---|---|
| UV sphere (arm X) | 16,128 | 86 | 96.4 % (84 patches) | 0 | 3.6 % (2 patches) |
| cushion (primary arm U) | 65,472 | 75 | 0 | 0.2 % (1 patch) | 99.8 % (74 patches) |

Arm X: 302 patches (UV sphere 86, cube 24, walls 192), 33,554,432 source records, 19,791,872 coupling records.

| Edit | Seed | Source traced again | Coupling traced again | Different records: source / kept rays / evaluated rays | Kept different | Return to rest different | Largest relative L2 of a state | Kept against evaluated rays: different receivers; states |
|---|---|---|---|---|---|---|---|---|
| nudge | 142001 | 5.9 % | 31.6 % | 0 / 0 / 0 | 0 | 0 | 6.9e-08 | 8; 1.3e-05 |
| nudge | 142002 | 5.9 % | 31.6 % | 0 / 0 / 0 | 0 | 0 | 7.1e-08 | 3; 7.2e-06 |
| far | 142001 | 9.8 % | 32.6 % | 0 / 0 / 0 | 0 | 0 | 7.0e-08 | 10; 1.3e-05 |
| far | 142002 | 9.8 % | 32.6 % | 0 / 0 / 0 | 0 | 0 | 7.0e-08 | 6; 2.5e-05 |
| cube_turn | 142001 | 7.2 % | 15.6 % | 0 / 0 / 0 | 0 | 0 | 7.0e-08 | 7; 1.4e-05 |
| cube_turn | 142002 | 7.2 % | 15.6 % | 0 / 0 / 0 | 0 | 0 | 7.0e-08 | 4; 5.2e-06 |
| both | 142001 | 23.3 % | 49.6 % | 0 / 0 / 0 | 0 | 0 | 6.8e-08 | 12; 1.3e-05 |
| both | 142002 | 23.3 % | 49.6 % | 0 / 0 / 0 | 0 | 0 | 7.0e-08 | 6; 2.5e-05 |

No edit: 0 records traced. Chain rest - nudge - far - both: 0 different for source and coupling, both seeds. Rays
at rest: kept against evaluated 4.5e-08 (origin) and 4.3e-08 (direction); 7 and 4 different receivers.

Seconds, record seed 142002 (test / tracing / full rebuild): coupling with evaluated rays 0.21 / 5.94 / 6.35 (nudge)
and 5.36 / 0.52 / 6.36 (cube_turn); with kept rays 0.07 / 0.48 / 0.81 and 0.09 / 0.12 / 0.82. First build 6.35 s
(evaluated) and 6.45 s (kept, of which 5.64 s to evaluate and keep the rays); every record again with kept rays
0.81 s.

### 13.3 Outcome

| Item | Outcome |
|---|---|
| X1: validity rule sound, states equal, on the atlas with charts from texture coordinates (B0, B1, B2) | SUPPORTED |
| X2: kept ray is the address's ray (B3) | SUPPORTED |

These two items stand beside V1 to V4 and do not enter them. No fidelity units were built for arm X.

## 14. Interpretation (mine, apart from the verdicts)

- V1 is NOT SUPPORTED by the criterion I froze, and I leave it so. What the failing record shows is narrower than
  "the validity rule misses a dependency on the moved object": the ray is 1.45 world units or more from the
  cushion, its geometry did not change, and the tracer returned the other of two triangles that share the hit edge
  once the scene held the cushion elsewhere. The rule's premise that an unchanged ray over unchanged geometry gives
  the same endpoint is true geometrically and not bit for bit with this tracer at a shared edge. B1 demands bit
  equality, so it fails.
- I do not read V1_C against V1_U as a difference between the two partitions. Sender (floor) and receiver (cube) of
  the record have the same patches in both arms; the arms draw different rays because the cushion's patch count
  shifts the record streams. With one event in this batch, which arm shows it looks like chance. The data cannot
  rule out that the atlas arm would show one at a larger exposure.
- The same holds backwards: the bit-equal results of WL142 (K-criteria) and WL142A (J1) are results at their
  exposure, not a guarantee. This batch puts a first number on the event: 1 record in 2 of 32 coupling rows here and
  none in the 32 rows of WL142 and WL142A; its size in the state was 1.8e-06 relative L2, and it did not move the
  fidelity (B4 holds with the selectively updated tables).
- The mechanism of WL142 / WL142A otherwise carries over to an asset mesh and to both kinds of atlas chart: on the
  cushion (geometry charts) and on the UV sphere (charts from texture coordinates) every table equalled its full
  re-trace, kept rays equalled evaluated rays to 5e-08, and the record state matched the canonical control.
- Kept rays matter more here than in WL142A: evaluating a sender ray from its address on the cushion costs 3.2 to
  4.2 us per record (WL142A's icosphere: 0.9 us), which is 92 to 94 % of a coupling build; with kept rays a full
  re-trace is 1.25 to 1.66 s instead of about 20 s.
- With kept rays the selective update of a cushion-only edit still costs 0.74 to 0.78 of a full re-trace while it
  traces 28 to 35 % of the records. That repeats WL142A's V3 finding (cost does not follow the traced share when the
  moved object is a mesh) on a second mesh and on the atlas; this batch froze no criterion on it.

## 15. Unresolved and limits

- A record whose ray passes through an edge shared by two triangles can change its endpoint between two scenes
  without any change of its own geometry. The selective update keeps such a record; a full re-trace may not. This
  batch measured one such event and did not test any way of handling it; its rate is known only from this exposure.
- One room, two objects, rigid edits, opaque surfaces, two record seeds per arm, one machine. No scene-scale case.
- Arm X is a synthetic UV sphere. No asset mesh whose own texture coordinates the atlas accepts was run (the
  cushion's are rejected; WL141A reports the same for the sofa and nearly all of the car shell).
- Arm X has no fidelity units and no cost decomposition; its seconds come from one record seed (section 13.1).
- The figures `01`, `02` and `09` show record seed 142001; the two failing rows are seed 142002 and have no image
  (the difference is one record; R differs by 1.8e-06 relative L2, far below the error scale of the figures).
- `index.html` keeps the frozen wording about the cushion's texture coordinates; `amendment1.html` and section 4
  correct it. `index.html` reports the frozen verdicts and does not contain sections 12 and 13.
- Seconds are indicative (one machine shared with other sessions; section 13.1 for the amendment and diagnostic).
- The number 142B is provisional; classification is the owner's.

## 16. Architecture verdict and reproducibility

- Nothing is adopted. No central document is changed. `coflo/` is unchanged by this batch. Which partition gate 1
  takes, whether records enter the canonical build, and any handling of edge ties are not decided here. No successor
  is authorised.
- Commits (branch `Canonical_CoFLO`, not pushed): freeze 93716cca; 5713ee24, 93b4d269 (Amendment 1 declared);
  6edd1090 (diagnostic declared); 8f1b930f (Amendment 2 declared); ae20a22e (primary and diagnostic results); the
  commit that carries this section adds the amendment result, the package and the report-script change of 13.1.
- To repeat: `bash experiments/coflo142b/run_all.sh` (primary, about 68 min on the RTX 5080),
  `bash experiments/coflo142b/run_diag1.sh` (about 6 min), `bash experiments/coflo142b/run_amend1.sh` (about
  13 min; run it alone). Python environment and seeds as in sections 0 and 3.2.
- Raw output (not tracked): `results/coflo142b/primary`, `results/coflo142b/diag1`, `results/coflo142b/amend1`.
- Reviewer package `evaluation/142B`: `index.html` / `index.pdf` (primary; figures 01 to 08), `amendment1.html` /
  `amendment1.pdf` (arm X; figure 09), `summary.json`, `amendment1_summary.json`, `manifest.json` (sha256 of the
  package files and of the raw sources; names the figures redrawn by Amendment 2).

## 17. Correction to section 14, and Amendment 3 (declared 2026-12-24 10:03, before its run)

**Correction.** Section 14 says "1 record in 2 of 32 coupling rows here". Counted as in section 12: the primary run
has 16 edit rows (two arms, four edits, two record seeds), each with two coupling tables (kept rays, evaluated
rays); the one record appears in 2 of the 16 edit rows, in both tables. Arm X adds 8 edit rows with none.

**Amendment 3: exposure.** Section 15 states that the rate of the event of section 12 is known only from the
exposure of this batch, and section 14 that the data cannot say whether the atlas arm would show one. With the time
left this morning I measure that directly:

- `experiments/coflo142b/run_exposure.py`, arms C and U on the cushion room, six new record seeds 142011 to 142016
  (coupling seed = record seed + 7, as before), the four edits of section 3.1, budgets of section 3.2.
- Tables only: the source table and the coupling table with kept rays. Per seed and edit the rest table is updated
  selectively and, separately, traced in full at the edited state, and the two are compared (the comparison of B1).
  No evaluated-ray table (in the primary run it showed the same record), no states, no images, no return to rest, no
  chain.
- Reported: per arm and table the number of differing records, how many of them the rule had kept, and for every
  differing record its endpoints in both tables and whether surface and distance are equal (the signature of the
  record of section 12).
- No criterion and no verdict. It is a count, reported beside the frozen verdicts. A check at a reduced budget runs
  first. One GPU process at a time (`run_amend3.sh`, launched once, nothing else of mine running).
- Output: raw `results/coflo142b/amend3`; `amendment3.html`, `amendment3.pdf`, `amendment3_summary.json` added to
  `evaluation/142B` by `report_amend3.py`, manifest updated.

## 18. Amendment 3 result: exposure (a count; changes no verdict)

Chain `run_amend3.sh`, 10:02:15 to 10:14:09 at e7e89d3a with a clean tree, alone on the GPU as far as this batch is
concerned: check at a reduced budget (7 s, no difference), arm C (6.4 min), arm U (5.3 min), report. The guard
stopped nothing; largest commit of one process 17.2 GB, least commit left to the system 26.5 GB. About 64 s per
record seed (arm C).

| Arm | Table | Record seeds | Rows (seed x edit) | Records per table | Records compared (rows x records) | Different records | of them kept by the rule | Rows with a difference |
|---|---|---|---|---|---|---|---|---|
| C (grid) | source | 6 | 24 | 33,554,432 | 805,306,368 | 0 | 0 | 0 |
| C (grid) | coupling, kept rays | 6 | 24 | 21,102,592 | 506,462,208 | 0 | 0 | 0 |
| U (atlas) | source | 6 | 24 | 33,554,432 | 805,306,368 | 0 | 0 | 0 |
| U (atlas) | coupling, kept rays | 6 | 24 | 19,070,976 | 457,703,424 | 0 | 0 | 0 |

With the six new record seeds no selectively updated table differs from its full re-trace, in either arm.

Together with the primary run (record seeds 142001 and 142002, kept-ray coupling table): arm C 32 rows, 2 of them
with the one record of section 12 (one record seed of eight); arm U 32 rows, none. Source tables: 32 rows per arm,
none.

Mine, apart from the count: the event of section 12 is rare at this budget (one record seed of eight on one arm)
and this run does not show it again; it gives no ground to tell the arms apart. It does not change V1, which stays
NOT SUPPORTED by the frozen criterion.

Package: `amendment3.html`, `amendment3.pdf`, `amendment3_summary.json` added to `evaluation/142B`; manifest updated
(`report_amend3.py`). Raw `results/coflo142b/amend3`.
