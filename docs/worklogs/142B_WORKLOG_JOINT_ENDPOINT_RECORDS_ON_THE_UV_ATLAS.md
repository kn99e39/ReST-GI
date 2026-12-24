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
