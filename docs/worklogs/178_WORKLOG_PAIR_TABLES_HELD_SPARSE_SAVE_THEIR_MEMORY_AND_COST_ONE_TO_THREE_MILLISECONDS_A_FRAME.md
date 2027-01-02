# WL178 — The relation's pair tables held sparse save their memory and cost one to three milliseconds a frame

Append-only record. Item A2 of the owner's directive (`evaluation/164/sources/00_directive.txt`) and of worklog 164 (section 5, "A2 No dense relation matrix"; section 9, row A2; section 10, "non-zero share of F; storage without the matrix"). The owner classifies.

- Date: 2027-01-02, 19:28, to 2027-01-03, 01:37 (clock of the PC). Machine: the local PC only (RTX 5080 16 GB, driver 610.88, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6); one GPU program at a time through `results/coflo150a/gpu.sh` (five agents of the optimisation session shared the lock), each under a bound of 30 GB on its host memory and of 0.85 of the card on torch's device memory: 13.5 GiB (2^30 bytes; the "13.6 GB" of the task).
- **What kind of progress this is: Runtime Optimization (memory).** The formulation, the states, the estimator and the values of F are what they were. The selective update of the learned Global factors is not touched: its rule and its tolerance are the same, and section 6 reports what it did in each arm, apart from the times.
- **No default changes.** `ClusterRelation(pairs="dense")` is the default and makes the two tables with the kernels that made them before. The new behaviour is behind `pairs="sparse"` (in the renderer: `FirstHitRenderer(clusters=dict(pairs="sparse"))`).
- Code: branch `worktree-wf_ff805404-069-1` (a worktree on `Canonical_CoFLO` `eba26ba3`; it continues the branch `worktree-wf_631177d4-bb4-2` of the first three attempts), commits `6a0cce28` (the form, tests, scripts), `a006aca2` (the repair of section 7), `59054287` and `cac325a0` (scripts, drafts), `c1f0bbf5` (the measured code and this worklog; the package names it) and the commit after it, which brings the package. Evaluation: `evaluation/178/`. Scripts: `experiments/coflo178/`. Raw data: `C:/Projects/ReST-GI/results/coflo178/` (not tracked).
- Seeds: no training. Images: 8 x 16 samples with the seeds 1000 + 7 j in every arm; frames: seeds 100 + k; the error at rest: two halves of 64 samples with the seeds 77000 and 77001. Two runs of an arm are two processes with the same seeds: what they differ by is what the device does differently from one process to the next.
- The work was cut off four times (a usage limit, the stops of the PC at 21:32 and 22:18, the end of a session at about 23:05) and taken up again each time from `results/coflo178/PROGRESS.md`. Section 7 says which numbers were taken again.

## 1. What the tables are, and the hypothesis

With a generator the cluster relation (`coflo/transport/cluster_relation.py`) holds the share of every patch's directions that every other patch fills, F [P, P] in float32, twice: `_far`, what the links between standing things bring with nothing in their way that moves (kept through every edit), and `_F`, the table of the present arrangement (a copy of `_far` at every update, to which the near entries, the changes of the reviewed links and the links of the moving shapes are added). 8 P^2 bytes: 0.41 GB at the 7,152 patches of Living Room 3, 2.52 GB at the 17,757 of BMW27. The generator reads F in two ways only: three products `F @ msg(t)` with 128 columns (`GlobalGenerator.tokens`) and the sums of the rows (the open share, one of its patch features).

Hypothesis (directive A2; worklog 164, section 5): the places of F that something fills can be held by themselves, filled directly from the links, with the same products and sums, so that the tables are never made; worth it for memory, not for time.

## 2. The rejection condition (written down at 19:35, before any number of this batch: `results/coflo178/PROGRESS.md`; the wording is the task's)

Sparse storage is not worth an option

- **R1** if on BMW27 the peak of device memory does not fall by at least the size of the tables it replaces (2 x 4 x 17,757^2 bytes = 2.522 GB = 2.349 GiB), or
- **R2** if the frame of Living Room 3 becomes slower by more than 0.3 ms with it. In that case it stays an option for scenes that do not fit otherwise, and the patch count at which it starts to pay in memory is given.

My reading, fixed at the same time: R1 is taken literally. A sparse form holds its own places, so beside the fall the fall net of what the sparse form holds is reported (fall + sparse bytes against 2.349 GiB), named as my second reading and not as the condition. The peak is `torch.cuda.max_memory_allocated` at the same place of the same script in both arms; where an arm runs out of memory, the last place both reached. R2: the median frame (state build and image, an object moving at every frame) at 4 samples and at 1, dense and sparse twice each, the difference beside what two runs of one arm differ by.

## 3. What was built

`ClusterRelation(pairs="sparse")`: `shares()` returns a `Pairs` in place of the table. Nothing of size P^2 is allocated at any moment (`_far` and `_F` stay None; a test asserts it).

- **The form.** Row after row of the patch that receives: the patch that sends (16 bits) and the share (float32) of every place that something fills, six bytes a place; `begin` [P + 1] says where the rows begin. A pair can stand there more than once (two near entries of one patch in two direction bins of the other, or a standing link and its change): the shares add up in the product as they do in the table.
- **Filled from the links.** The kernels that fill the table (`near_factors`, `far_factors`, `far_changes`; `share_out`) have twins that are asked twice: first how many places each row needs (`near_pairs_count`, `far_pairs_count`), then for the places (`near_pairs`, `far_pairs`), with the same arithmetic for each share (`each_share`). The values of F are the table's: largest difference of the table made from the places 3e-7 (section 4).
- **Two parts, as the tables are two.** `Pairs.stand`: the places of the links between standing things, made once for a division of the scene into bodies and kept through every edit (what `_far` is for). `Pairs.move`: at every update the near entries, what the reviewed links bring more or less, and the links of the moving shapes. The copy of the standing table at every update (0.51 ms of 0.80 in Living Room 3) is gone; counting and filling take its place (0.88 ms).
- **The product** `F @ x` (`pairs_times`): a lane is a row of the result and four of its columns, so that the 32 lanes of a row read the same places of x side by side; for a number of columns that four does not divide, `pairs_times_one`. The row sums: `pairs_sums`, in double.
- **Room without waiting.** As the relation's own launches, `move` has room for the places of the last update and an eighth more (and 4,096), and `settle()` says whether that was enough; if not, the relation counts as another one (`version`) and the renderer composes once more, as it does for a relation whose launches had too few lanes. The host asks how many places there are, and waits, only where an update waits already: the first time, when what stands has changed, and after an update of the relation or of the places that was cut short (`Pairs.forget`). Section 7 says why the second and third of these were added.
- **Tests** (`tests/test_coflo_cluster_relation.py`, three new): the table made from the places, `F @ x` (128 columns and 5) and the row sums against the dense relation through five arrangements, 2e-6 and 2e-5; the standing part is the same tensors with the same numbers through the edits; the relation itself is the same to the last bit in both modes; the default launches the three old kernels and none of the new ones, returns its `_F`, and agrees with the old kernels run on zeros; an update that had too little room says so, and the next one has it; the renderer with a generator makes the same state (5e-3; see section 7 for why this bound did not notice what the control arm of section 6 did).

New hand-set values, none of which enters a result (they decide only how often an update has to be composed again, and how much memory is held in reserve): the room of the moving places (those of the last update + 1/8 + 4,096, allocated with a further eighth; given back when more than four times that and 2^20 are held), after the pattern of `ClusterRelation._send` and `_spots_for`. A limit: the number of a sending patch has 16 bits (65,536 patches; the relation itself stops at 32,768).

## 4. The table itself: one relation held both ways (Living Room 3, 7,152 patches; `probe.py`, `results/coflo178/probe_lr3.json`)

The probe's prediction, written in the plan before the launch: the sparse product equals the dense one within 1e-5 of the largest number. It held (1.4e-6).

| sofa at | -6 cm | -10 cm |
| --- | --- | --- |
| places of F that are not 0 | 8,633,079 of 51,151,104 (16.9 %) | 8,629,050 (16.9 %) |
| places held sparse; of them of standing links | 10,352,960; 7,374,062 | 10,363,472; 7,374,062 |
| held: the two tables / the sparse form | 409 MB / 67 MB | 409 / 67 |
| table made from the places against the dense one, largest difference (largest entry 0.97) | 3.3e-7 | 4.2e-7 |
| `F @ x`, 128 columns: sparse against dense in float32 (largest number 3.31) | 4.8e-6 | 3.3e-6 |
| .. dense by the tensor cores against dense in float32 (what the renderer does today) | 1.5e-3 | 1.5e-3 |
| row sums: sparse against dense (largest 1.12) | 4.2e-7 | 5.4e-7 |
| one product: dense by tensor cores / dense float32 / sparse / sparse, one column a lane / cuSPARSE | 0.30 / 0.39 / 1.25 / 1.35 / 1.02 ms | 0.30 / 0.39 / 1.30 / 1.39 / 1.01 |
| the generator's tokens (three products): dense by tensor cores / dense float32 / sparse | 1.24 / 1.76 / 4.37 ms | 1.24 / 1.75 / 4.26 |
| filling at an update: dense (of it the copy of the standing table) / sparse | 0.80 (0.51) / 0.88 ms | 0.80 (0.51) / 0.88 |

- The places held are 1.2 times the places filled: a pair that a standing link fills and whose link the sofa changes stands twice, and so does a near pair seen in two direction bins.
- **The product is where the time goes.** The dense product does 6.5e9 multiplications in 0.30 ms on the tensor cores; the sparse one does 1.3e9 (a fifth) in 1.25 ms: each place reads 512 bytes of x for the 128 columns, and that reading, not the arithmetic, is its time. cuSPARSE on a CSR table without the doubled places (8.6 M) takes 1.02 ms: the kernel here is at what the library reaches for a place. At this rate a sparse product is faster than the dense one only below some 4 % of the places filled; Living Room 3 has 17 %, BMW27 10 %.
- The sparse product is the more exact of the two: it differs from the float32 product by 4.8e-6, the tensor cores' by 1.5e-3.

## 5. BMW27 with its generator (17,757 patches; price 6e-5 as `results/bmw_memory/README.md`, and 8e-5; `frames_bmw27.json`, `frames_bmw27_8e-5.json`, with `torch.cuda.memory_summary` at each failure in `*_memory.txt`)

The renderer as it is by default but for the price, weights `results/coflo140d/bmw27/repaired_1.pt`, carrier `results/coflo140d/kept/bmw27`, scene `scene_bmw27_noglass.xml`, 640 x 360, torch at most 13.5 GiB. One arm a process. GiB = 2^30 bytes.

| | dense, 6e-5 | sparse, 6e-5 | dense, 8e-5 | sparse, 8e-5 |
| --- | --- | --- | --- | --- |
| pair tables held | 2,522.5 MB (2.349 GiB) | 195.0 MB (0.182 GiB): 31,924,855 places, 30,054,646 of standing links | 2,522.5 MB | 195.0 MB |
| peak, renderer made (no table yet) | 9.32 GiB | 9.32 | 9.30 | 9.30 |
| peak, eight builds at rest | **out of memory** in the first build: 13.07 GiB in use, 452 MiB asked (`delta_chains._project`) | 12.39 GiB | **out of memory**: 12.88 GiB in use, 452 MiB asked (the same place) | 12.30 GiB |
| image at rest against path tracing (debiased blocks) | - | 1.87 +- 0.13 %, light 99.47 % | - | 1.90 +- 0.13 %, light 99.54 % |
| the first edit (the car moves for the first time) | - | **out of memory**: 12.08 GiB in use, 1.22 GiB reserved but not allocated, 262 MiB asked (`exposure.py:186 _points`, from `link_coupling.update`) | - | **out of memory**: 11.96 GiB in use, 1.33 GiB reserved but not allocated, 262 MiB asked (the same place) |

- **With the car moving BMW27 does not stay below 13.5 GiB, with or without the tables.** With the sparse form it gets through what the dense arm cannot do at all on this card: the builds at rest and an image at rest, whose error against path tracing (1.87 +- 0.13 %) is the one that `results/bmw_memory` reports for its lean runs.
- **What is largest at the failure of the sparse arm** (6e-5; tensors reached from the renderer, MB): `factors.full` 1,167 (the learned factor a of the 5,937 patches that hold directions, float32), `factors.c` 1,091, `points._tables[0]` 828, the relation's `_stood_spots` 318, `points.standing.sum.flat` 272, `state.readout.response._weighs[0].product` 244, `state.readout.lobes[0].weigh.product` 203, `clusters.seen` 189, `state.readout.response.matrix` and `._uneven` 174 each, `points._kept.held['start']` and `['along']` 158 each, the relation's `hits_stood` and `hits` 145 each. In the dense arm the two tables stand above all of these with 1,261 each. None of the others was touched: they belong to the other session's work on BMW27's memory.
- **The peak of a whole frame cannot be compared on BMW27**: the dense arm has none. At the builds at rest the dense arm had 13.25 GiB allocated at most before it failed and the sparse arm peaked at 12.39, which bounds the fall from below by 0.86 GiB and says no more. The tables were therefore measured by themselves in the same renderer, in a place that both arms reach (next).

### The tables alone in BMW27's renderer (`tables.py`; `results/coflo178/tables_bmw27.json`, and `tables_lr3.json` as a check with a known answer)

The renderer is made as above. Then nothing of a build is done but what the tables need: the relation is brought up to date (`LinkCoupling.update`) and the generator's geometry is asked (`patch_geometry`, which asks `shares`), at rest and then through twelve edits (the car goes on by two centimetres each time). The level before is torch's allocated memory with the renderer made and the relation up to date; the peak is the largest allocation since. One process an arm. GiB.

| | BMW27 dense | BMW27 sparse | **fall** | Living Room 3 dense | Living Room 3 sparse | fall |
| --- | --- | --- | --- | --- | --- | --- |
| allocated before the tables | 8.492 | 8.492 | | 4.886 | 4.886 | |
| at rest: held more / the peak above the level before | 2.364 / 2.432 | 0.197 / 0.265 | 2.167 / **2.167** | 0.388 / 0.415 | 0.057 / 0.084 | 0.331 / 0.331 |
| through twelve edits: held more / the peak above the level before | 2.826 / 3.243 | 0.634 / 1.077 | 2.192 / **2.166** | 0.531 / 0.717 | 0.212 / 0.386 | 0.319 / 0.331 |
| the highest level reached | 11.735 | 9.569 | | 5.603 | 5.272 | |
| what the tables or the sparse form hold | 2.349 | 0.182 at rest, 0.222 with the car moved | | 0.381 | 0.062 | |
| places filled in the table / held sparse (of them of standing links), car moved | 30,256,291 of 315,311,049 (9.60 %) | 34,344,706 (14,735,061) | | 8,624,260 (16.9 %) | 10,369,082 (7,374,062) | |
| one product F @ x, 128 columns / the generator's tokens / filling at an update, ms | 1.79 / 6.11 / 4.72 | 3.80 / 11.99 / 3.26 | | 0.30 / 1.24 / 0.80 | 1.29 / 4.29 / 0.87 | |

- **On BMW27 the peak falls by 2.166 GiB with the car moving (2.167 at rest). The tables are 2.349 GiB.** The fall is what the tables hold less what the sparse form holds (0.182 GiB at rest), to the megabyte at rest: no table and nothing else of size P^2 is made on the way.
- The check holds: in Living Room 3 the tables alone give a fall of 0.331 GiB, and whole frames gave 0.330 (section 6).
- "Held more" after the edits contains what the relation's own update allocates once a shape moves (0.42 to 0.46 GiB on BMW27, the same in both arms); it is not of the tables.
- **The time at BMW27's size** (the parts by themselves; no frame can be timed there): the three products cost 11.99 ms in place of 6.11, and filling costs 3.26 ms in place of 4.72 (the dense way copies 1.26 GB at every update). Together 4.4 ms more an update.
- The first run of the dense arm (01:02) gave its levels and then ran out of memory in the script's own count of the filled places (`(F != 0).sum()` makes P^2 numbers of 64 bits, 2.35 GiB); the count now goes row by row and the arm was run again (01:24): the levels are the same to the megabyte (the peak 11.735 both times; "held more" after the edits 2.786 the first time and 2.826 the second). The first rows: `results/coflo178/first/tables_bmw27_0102_dense_without_its_count.json`.

## 6. Living Room 3, the Spaceship among pillars, the Dining Room: time, memory, image (`frames.py`; `results/coflo178/frames_lr3.json`, `frames_pillars.json`, `frames_dining.json` and the images `frames_<scene>_<arm>.npz`)

The renderer as it is by default with the scene's generator and no Reconstructor. Scenes, carriers and weights as the worklogs 163, 165 and 166 load them, all on the partition in force: Living Room 3 (`scene_lr3_shelf.xml`, `results/coflo140d/shelf`, 7,152 patches; the sofa goes back by a centimetre a frame and returns after twelve), the Spaceship among pillars (`experiments/coflo162/three.py`, generator `results/coflo140e/trained/pillars_many_1.pt`, 8,228 patches; the ship on its path of 48 placements), the Dining Room (`experiments/coflo152/dining.py`, generator `results/coflo141b/dining_nofit_1/generator.pt`, 4,107 patches, which is the count behind the 0.135 GB of worklog 164; its five groups go to and fro, 48 arrangements). Every frame is an edit.

Three arms, each in a process of its own, several of them one after the other under one hold of the GPU lock: **dense** (the default), **sparse**, and a **control** that has the dense tables but makes the three products in full float32, as the sparse form does. The dense product goes through the tensor cores, whose factors have ten bits; what the control differs by from the default is that rounding and not the storage. Dense and sparse ran twice (among the pillars four times: see below); a difference is that of the means of the runs, and the number in brackets beside it is the largest of what the runs of one arm differ by.

**Why one arm a process.** The first launch ran four arms in one process. What a renderer leaves behind there made the frames of the next arm 8 ms slower (dense 25.6 ms as the first arm, 33.5 as the third) and added 2.5 GiB to its peak (`frames_lr3_one_process.json`, kept as evidence; none of its times or peaks is used).

### Runtime: the time of a frame (from the edit to the idle device: place, state build, image), medians of 48 frames after 24

| | Living Room 3 | Spaceship among pillars | Dining Room |
| --- | --- | --- | --- |
| 4 samples, ms: dense (the runs) | 25.49 / 25.51 | 24.10 / 22.66 / 22.73 / 22.77 | 13.63 / 13.73 |
| .. sparse (the runs) | 28.52 / 28.62 | 24.96 / 25.01 / 24.97 / 25.76 | 15.48 / 15.44 |
| .. control | 25.84 | 23.36 | 13.74 |
| **sparse - dense** (runs of one arm differ by) | **+3.07** (0.10) | **+2.11** (1.44) | **+1.78** (0.09) |
| control - dense | +0.33 (0.02) | +0.30 (1.44) | +0.06 (0.09) |
| 1 sample, ms: dense | 24.25 / 24.26 | 23.09 / 20.80 / 20.96 / 20.95 | 12.87 / 13.01 |
| .. sparse | 27.27 / 27.31 | 23.45 / 23.39 / 23.22 / 24.23 | 14.09 / 14.16 |
| .. control | 24.56 | 21.31 | 12.92 |
| **sparse - dense** (runs) | **+3.04** (0.04) | **+2.12** (2.30) | **+1.19** (0.13) |
| the steps of an update one after the other, sum, ms: dense / sparse | 23.33, 23.44 / 26.08, 25.86 | 20.23, 20.01, 19.79, 19.83 / 22.00, 21.78, 21.84, 22.06 | 11.92, 11.98 / 13.45, 13.31 |
| .. sparse - dense (runs) | +2.58 (0.22) | +1.95 (0.45) | +1.43 (0.14) |
| the generator's tokens by themselves (three products), ms: dense / sparse / control | 1.24, 1.25 / 4.21, 4.25 / 1.56 | 1.62, 1.60, 1.60, 1.61 / 3.79, 3.77, 3.75, 3.81 / 2.01 | 0.75, 0.75 / 2.40, 2.39 / 0.80 |
| .. sparse - dense (runs) | +2.98 (0.04) | +2.18 (0.06) | +1.64 (0.01) |
| one product F @ x, 128 columns, ms: dense / sparse | 0.30 / 1.26 | 0.39 / 1.15 | 0.13 / 0.69 |
| filling at an update, ms: dense / sparse | 0.80 / 0.90 | 1.09 / 1.07 | 0.30 / 0.49 |

- **The sparse form makes a frame slower in all three scenes**, by what the three products cost more. Living Room 3: 3.07 ms at 4 samples and 3.04 at 1, thirty times what two runs differ by. Dining Room: 1.78 and 1.19 ms.
- **Among the pillars two runs did not show it, four do.** In the first launch (00:40) the two dense runs differed by 1.44 ms at 4 samples and by 2.30 at 1, as much as sparse differed from their mean (+1.61, +1.47): the first process of that launch, a dense one, was the slow one (24.10 ms; the ship's 48 placements cost between 22 and 31 ms a frame). Two more runs of each arm were therefore made (01:26, a sparse one first). The other three dense runs lie within 0.11 ms of each other (22.66 to 22.77), the four sparse ones within 0.80 (24.96 to 25.76), and every sparse run is slower than every dense one, at 4 samples by 0.86 ms at least and at 1 sample by 0.13 at least. The means differ by 2.11 and 2.12 ms. The parts measured by themselves agree: the tokens cost 2.18 ms more (runs 0.06), the steps of an update one after the other 1.95 (0.45). All eight runs are in the table; none is left out of a mean.
- The control says how much of this the tensor cores earn for the dense tables: 0.33 ms a frame in Living Room 3, nothing that can be told in the other two (0.30 among the pillars is within what the dense runs differ by). The rest is the scattered reading of the sparse product (section 4).
- Filling is not where the time goes: the sparse form fills in 0.1 to 0.2 ms more than the dense one in two scenes and in the same time among the pillars.

### Memory: the peak of torch's device memory over the whole run of an arm (renderer made, builds at rest, images, frames at 4 and 1 samples), GiB

| | Living Room 3, 7,152 patches | Spaceship among pillars, 8,228 | Dining Room, 4,107 |
| --- | --- | --- | --- |
| the two dense tables (8 P^2 bytes) | 0.381 | 0.504 | 0.126 |
| the sparse form; its places (as a share of P^2; a pair can stand twice) | 0.062; 10,369,082 (20.3 %) | 0.066; 10,337,382 (15.3 %) | 0.035; 5,858,332 (34.7 %) |
| peak allocated: dense (the runs) | 8.295 / 8.295 | 7.080 / 7.084 / 7.082 / 7.082 | 5.085 / 5.085 |
| .. sparse (the runs) | 7.965 / 7.965 | 6.645 / 6.640 / 6.645 / 6.644 | 4.996 / 4.996 |
| **sparse - dense** (runs) | **-0.330** (0.000) | **-0.439** (0.005) | **-0.088** (0.000) |
| the tables less the sparse form | 0.319 | 0.438 | 0.091 |
| peak reserved: dense / sparse | 10.80 / 10.39, 10.35 | 9.05 / 8.79 | 6.78 / 6.73 |

- The peak falls by what the tables hold more than the sparse form, within 0.01 GiB, in every scene: nothing of size P^2 is made on the way (a test asserts it of the relation; here it shows in the peak).
- The sparse form holds less than the tables at every patch count measured: six bytes for each of 15 to 35 % of the places against eight bytes for every place.

### The image: 128 samples with the same random numbers in every arm, no Reconstructor; relative L2 of the difference (largest difference of a pixel, radiance)

| | sparse - dense | dense - dense (two processes) | sparse - sparse (two processes) | sparse - control | control - dense | brightest pixel | PSNR against path tracing, dB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Living Room 3, sofa at -1 cm | 9.1e-6 (2.6e-4) | 4.9e-6 (2.6e-4) | 3.2e-6 (4.5e-5) | 2.4e-6 (4.7e-5) | 9.4e-6 (2.6e-4) | 1.32 | no reference of the motion here |
| .. at -6 cm | 8.9e-6 (2.6e-4) | 4.9e-6 (2.6e-4) | 3.2e-6 (4.4e-5) | 2.6e-6 (4.5e-5) | 9.4e-6 (2.6e-4) | 1.32 | |
| .. at -10 cm | 9.0e-6 (2.7e-4) | 5.0e-6 (2.6e-4) | 3.2e-6 (4.5e-5) | 2.6e-6 (4.4e-5) | 9.0e-6 (2.7e-4) | 1.32 | |
| Spaceship among pillars, placement 0 | 2.0e-7 (5.4e-6) | 1.7e-8 (5.2e-7) | 3.1e-8 (2.7e-7) | 4.7e-8 (1.3e-6) | 1.9e-7 (4.1e-6) | 3.94 | 38.4112 in every arm |
| .. placement 16 | 1.3e-7 (2.2e-6) | 2.2e-8 (3.0e-7) | 3.3e-8 (9.2e-7) | 3.1e-8 (6.6e-7) | 1.3e-7 (2.3e-6) | 3.89 | 38.4839 in every arm |
| .. placement 32 | 1.1e-7 (2.3e-6) | 2.8e-8 (4.3e-7) | 3.4e-8 (3.6e-7) | 3.2e-8 (2.4e-7) | 1.2e-7 (2.2e-6) | 3.89 | 38.1970 in every arm |
| Dining Room, arrangement 0 | 8.9e-7 (3.5e-5) | 1.3e-7 (3.0e-6) | 9.8e-8 (1.9e-6) | 3.4e-7 (2.9e-6) | 8.1e-7 (3.2e-5) | 11.4 | no reference of the motion here |
| .. arrangement 16 | 6.0e-7 (1.5e-5) | 1.5e-7 (4.1e-6) | 8.6e-8 (1.9e-6) | 3.5e-7 (2.9e-6) | 5.8e-7 (1.3e-5) | 25.0 | |
| .. arrangement 32 | 5.5e-7 (1.2e-5) | 1.3e-7 (3.7e-6) | 1.7e-7 (2.4e-6) | 4.0e-7 (4.1e-6) | 4.6e-7 (8.6e-6) | 7.9 | |

- **The image is unchanged.** The largest difference of a pixel between sparse and dense is 2.7e-4 of a brightest pixel of 1.32 (Living Room 3; two dense processes differ by 2.6e-4 there), 3.5e-5 of 11.4 (Dining Room), 5.4e-6 of 3.94 (pillars). As an image shown from 0 to 1 the largest difference is 2.7e-4, a fifteenth of a step of eight bits.
- Where sparse - dense is above what two processes differ by (pillars and Dining Room, by a factor of four to twelve), the control - dense is as large: it is the rounding of the tensor cores in the dense product, which the sparse product does not have. Sparse against the control is 3e-8 to 4e-7.
- Path tracing does not tell the arms apart where there is a reference (pillars, 32,768 samples: the PSNR agrees to the fourth decimal in all five processes). Living Room 3 has a reference at rest: the error in debiased blocks is 3.2216 +- 0.105 % in the dense runs, 3.2216 in the sparse ones and in the control, light 100.58 % in all.

### Selective update of the learned Global factors (apart from the runtime): patches whose factors c and a an edit made again, mean of 20 builds; the rule and its tolerance (0.1) are untouched

| | dense (the runs) | sparse (the runs) | control |
| --- | --- | --- | --- |
| Living Room 3, of 7,152: made again at a build | 156.15 / 156.15 | 156.05 / 156.05 | 156.05 |
| .. mean distance of the kept ones, % | 1.135 / 1.135 | 1.136 / 1.136 | 1.136 |
| Spaceship among pillars, of 8,228 | 783.1 in all four | 783.1 / 783.1 / 783.15 / 783.05 | 783.15 |
| .. mean distance, % | 2.809 in all four | 2.807 / 2.807 / 2.806 / 2.809 | 2.805 |
| Dining Room, of 4,107 | 213.3 / 213.3 | 213.2 / 213.25 | 213.25 |
| .. mean distance, % | 0.533 / 0.533 | 0.538 / 0.537 | 0.535 |

The sparse form keeps the same factors as the dense tables: the counts differ by a patch in ten builds, and where they differ the control differs in the same way (the tokens in full float32 fall on the other side of the tolerance for a patch now and then). No time of the table above comes from a factor kept or not kept.

## 7. A defect of the first form of the sparse update, which the control arm found; what was taken again

- **The defect.** The first launch of Living Room 3 with one arm a process (20:40) gave sparse - dense = 2.2e-3 in relative L2 (largest 0.019 of 1.32), two hundred times the 8e-6 of the control against dense in the same launch: so not the tensor cores' rounding. The learned factors differed too: 154.65 patches made again at a build against 156.15, and a mean distance of the kept ones of 1.59 % against 1.13 %. Cause, by reading the code: at the first edit the places of the moving part grow about sevenfold; the room of the update before was too small; the renderer composed once more; and `KeptFactors` kept, within its tolerance, factors that it had made from the composition that was cut short. The dense tables go through fewer such compositions.
- **The repair** (`a006aca2`): `Pairs.forget()`: the host asks for the number of places, and waits, when what stands has changed and after the relation itself was made anew (`settle`), so that no composition is made from places that were cut short where the count can be known. With it sparse - dense is 9e-6, what two dense processes differ by (section 6), and the factors made again are the control's. The figure `04_lr3_first_form_of_the_sparse_update_against_dense.png` shows the defect; the rows of that launch are in `results/coflo178/first/` and `frames_lr3_first_sparse.*`.
- **Why the test did not notice.** The test of the renderer compared the states of the two modes within 5e-3, a bound that had to hold the tensor cores' rounding of the tokens and the tolerance of the kept factors; the defect (2e-3 in the image) was below it. The control arm is what told the two apart. The test is unchanged in its bound; the room-too-small case has a test of its own (`test_pairs_that_had_too_little_room_are_asked_for_again`), which compares an updated sparse relation with an updated dense one, 9e-8. An updated dense table itself differs from a new start by 2 places of 432,964 on that scene (2.8e-4; `tests_room_diagnosis.log`): that is of the relation's update as it was before this work, not of the sparse form.
- **Taken again.** Living Room 3: all five arms once more in one launch with the repaired form (22:49 to 22:53); every number of section 6 is of that launch. The Spaceship among pillars: the launch of 21:21 failed in five seconds in every arm (the loader placed the ship before the renderer was made without telling Mitsuba's scene: `scenes178.py`, repaired); the launch of 22:16 was in its first arm when the PC stopped at 22:18, and its `frames_pillars.json` was left as 855 NUL bytes (kept as `first/frames_pillars_damaged_2218.json`); all five arms were taken whole on 01-03, 00:40 to 00:48, together with the Dining Room, which had not run before, and two more runs of dense and of sparse at 01:26 to 01:29 (section 6). BMW27 (20:56 to 21:21) was not taken again: its rows are of the builds at rest and of the failure at the first edit, before any place of an update is asked twice.
- **The two stops of the PC (21:32, 22:18).** Every file of `results/coflo178/` was read again on 01-03: no NUL byte but in the one file named above, every json parses, every npz loads. Written between 21:20 and 21:32: `frames_bmw27_8e-5.*` (21:20, 21:21; whole) and `chain.log`. Written between 22:13 and 22:19: the copies in `first/` (whole) and the damaged file. No number of this worklog is read from a file that was being written at a stop.

## 8. Verdict against the rejection condition

The condition, as section 2 has it: sparse storage is not worth an option if (R1) on BMW27 the peak does not fall by at least the size of the tables it replaces, or (R2) the frame of Living Room 3 becomes slower by more than 0.3 ms; in the case of R2 it stays an option for scenes that do not fit otherwise.

- **R2 is met.** The frame of Living Room 3 is slower by 3.07 ms at 4 samples and by 3.04 at 1 (two runs of an arm differ by 0.10 and 0.04): ten times the 0.3 ms. The Dining Room (+1.78, +1.19) and the Spaceship among pillars (+2.11, +2.12) are slower as well.
- **R1, read by the letter, is met too.** On BMW27 the peak falls by 2.166 GiB with the car moving and by 2.167 at rest (the tables alone, section 5), and the tables are 2.349 GiB: 0.18 GiB, or 8 %, short of their size. By the second reading that was written down with the condition (the fall and what the sparse form holds together against the tables) it is not met: 2.167 + 0.182 = 2.349 at rest, 2.166 + 0.222 = 2.388 with the car moving. What is short is the sparse form itself and nothing else. The fall of a whole frame's peak could not be measured on BMW27, because the dense arm builds no frame there (section 5); where both arms build frames the whole frame's peak falls by the tables less the sparse form as well (0.330 of 0.381 GiB, 0.439 of 0.504, 0.088 of 0.126).
- **So, by the condition as written, sparse storage is not worth an option for its own sake**, and by the condition's own second half it stays one for scenes that do not fit otherwise. `pairs="sparse"` is an argument; the default is the dense tables and makes what it made.
- **What it does for the one scene that does not fit.** With the dense tables BMW27 with its generator runs out of memory in its first build at rest. With the sparse form it builds at rest and gives its image at rest (peak 12.39 GiB; error against path tracing 1.87 +- 0.13 %). It does **not** stay below 13.5 GiB with the car moving: the first edit runs out of memory with 12.08 GiB in use (section 5 lists what is largest then).
- **At which patch count it starts to pay in memory.** The form holds less than the tables at every count measured, and the peak falls by the difference: 0.088 GiB at 4,107 patches (70 % of the tables), 0.330 at 7,152 (87 %), 0.439 at 8,228 (87 %), 2.167 at 17,757 (92 %). The three scenes that fit have 5 GiB and more to spare below the 13.5 (peaks 5.1, 8.3, 7.1 GiB), so the fall buys them nothing, and costs 1.2 to 3.1 ms a frame. It decides something only where a scene's peak with the tables is above the card's limit and within the fall of it: of the scenes measured that is BMW27 (17,757 patches) at rest alone. No scene between 8,228 and 17,757 patches was measured; by arithmetic the two tables pass 1 GiB at 11,586 patches and 2 GiB at 16,384.
- **The image** is not a ground for either arm: sparse and dense agree to what two processes of one arm differ by or to the tensor cores' rounding (largest difference of a pixel 2.7e-4 of 1.32), and path tracing does not tell them apart (38.4112 dB in every arm among the pillars). By the owner's rule the faster one stays where both fit: the dense tables.

## 9. Own assessment (not a verdict)

- The hypothesis of worklog 164 was "worth it for memory, not for time", and that is what came out, with a number on each side: the form gives back nine tenths of the tables' memory at BMW27's size (2.17 of 2.35 GiB) and costs the three products their tensor cores (3 ms a frame in Living Room 3, 6 ms an update at BMW27's size, of which the cheaper filling gives 1.5 back).
- The cost is not in the form's upkeep. Filling it from the links costs what copying and filling the tables costs. It is in `F @ x`: at 10 to 35 % of the places filled, 128 columns wide, the sparse product reads 512 bytes of x for every place, and cuSPARSE does no better on the same table (section 4).
- For BMW27 the tables were the largest single thing the renderer held, and without them it still does not get through its first edit: what is left is many allocations of 0.15 to 1.2 GB, and a tenth of the reserved memory that no allocation of 262 MiB fitted into.

## 10. Limits, and what was not done

- One card, one driver. Memory is what torch allocates (and reserves); what Dr.Jit and OptiX hold beside it is not in these numbers, and is the same in both arms.
- BMW27's dense arm never builds a frame on this card, so the fall of the whole frame's peak cannot be measured there; section 5 gives the tables alone in BMW27's renderer, and the three scenes of section 6 give the whole frame where both arms fit.
- No path-traced reference of the measured motion for Living Room 3 (at rest only) and the Dining Room. The arms' images agree to 1e-5 and better there, so no judge was needed to tell which is nearer.
- Among the pillars one of four dense runs is 1.4 ms slower than the other three, which lie within 0.11 ms; why that process was slow is not known (it was the first after another session's launch).
- The sparse form has no gradient (`F @ x` refuses an x that asks for one): training keeps the dense tables. The number of a sending patch has 16 bits.
- Not measured: a patch count between 8,228 and 17,757; the Spaceship's other two scenes; Lego; a relation without a generator (it holds no table in either mode).
- Not tried: any other form that keeps the tensor cores' product with less than two tables (one dense table filled from sparse standing places at every update; a table in half precision). Whether one of them gives most of the memory back without the three milliseconds is open.
- Not repaired, because it belongs to the other session's work on BMW27's memory: everything else that BMW27's renderer holds (section 5).
- Tests: `tests/test_coflo_cluster_relation.py` whole (18 tests) with the code as committed (`tests_relation_final.log`), `tests/test_coflo_relation_generator.py` (19) and `tests/test_coflo_kept_factors.py` (9) in `tables_bmw27.log`, `tests/test_coflo_first_hit_renderer.py` (4) in `tables_bmw27_b.log`: all pass, one file a process. The other test files were not run.

## 11. Files

- Code: `coflo/transport/cluster_relation.py` (`ClusterRelation(pairs=)`, `Pairs`, `settle`), `coflo/transport/cluster_relation.cu` (`near_pairs_count`, `near_pairs`, `far_pairs_count`, `far_pairs`, `pairs_sums`, `pairs_times`, `pairs_times_one`), `tests/test_coflo_cluster_relation.py` (three tests).
- Scripts, `experiments/coflo178/`: `scenes178.py` (the loaders), `probe.py` (section 4), `frames.py` (sections 5 and 6; one arm a process), `tables.py` (section 5, the tables alone), `run_tests.py`, `report178.py` (the package), `run.sh` (one program through the lock), `arms.sh` and `together.sh` (several processes under one hold of the lock), `chain.sh`, `chain2.sh`, `chain3.sh` (the chains of the earlier attempts, as they ran).
- Evaluation: `evaluation/178/`: `index.html`, `index.pdf`, the figures of the three scenes (dense, sparse, their difference and the differences that stand for the noise, all on one scale of 0.03 of the shown range), the figure of the defect of section 7, `summary.json` (every number here), `manifest.json` (sha256 of the package and of the raw files it was made from), the four `*_memory_summary.txt` of BMW27's failures. The arms have the same patches: no partition is drawn.
- Raw data: `C:/Projects/ReST-GI/results/coflo178/` (`PROGRESS.md` is the agents' own log of the attempts).
