# WL178 — The relation's pair tables held sparse save their memory and cost Living Room 3 three milliseconds a frame

Append-only record. Item A2 of the owner's directive (`evaluation/164/sources/00_directive.txt`) and of worklog 164 (section 5, "A2 No dense relation matrix"; section 9, row A2; section 10, "non-zero share of F; storage without the matrix"). The owner classifies.

DRAFT WHILE THE LAUNCHES WAIT IN THE QUEUE (21:05): sections 4 to 8 are filled in as the numbers arrive; `results/coflo178/PROGRESS.md` says what is done.

- Date: 2027-01-02, 19:28 to (open). Machine: the local PC only (RTX 5080 16 GB, driver 610.88, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6); one GPU program at a time through `results/coflo150a/gpu.sh` (five agents of the optimisation session shared the lock), each under a bound of 30 GB on its host memory and of 0.85 of the card on torch's device memory: 13.5 GiB (2^30 bytes; the "13.6 GB" of the task).
- **What kind of progress this is: Runtime Optimization (memory).** The formulation, the states, the estimator and the values of F are what they were. The selective update of the learned Global factors is not touched: its rule and its tolerance are the same, and section 6 reports what it did in each arm, apart from the times.
- **No default changes.** `ClusterRelation(pairs="dense")` is the default and makes the two tables with the kernels that made them before. The new behaviour is behind `pairs="sparse"` (in the renderer: `FirstHitRenderer(clusters=dict(pairs="sparse"))`).
- Code: branch `worktree-wf_631177d4-bb4-2` (a worktree on `Canonical_CoFLO` `eba26ba3`), commits `6a0cce28` and `a006aca2`, and the commit that brings this worklog. Evaluation: `evaluation/178/`. Scripts: `experiments/coflo178/`. Raw data: `C:/Projects/ReST-GI/results/coflo178/` (not tracked).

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
- **Tests** (`tests/test_coflo_cluster_relation.py`, three new): the table made from the places, `F @ x` (128 columns and 5) and the row sums against the dense relation through five arrangements, 2e-6 and 2e-5; the standing part is the same tensors with the same numbers through the edits; the relation itself is the same to the last bit in both modes; the default launches the three old kernels and none of the new ones, returns its `_F`, and agrees with the old kernels run on zeros; an update that had too little room says so, and the next one has it; the renderer with a generator makes the same state (5e-3; see section 7 for why this bound did not notice what the control arm of section 5 did).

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
- **R1 cannot be read off BMW27**: the dense arm has no peak to compare. What can be said: at the builds at rest the dense arm had 13.25 GiB allocated at most before it failed and the sparse arm peaked at 12.39, so the fall is at least 0.86 GiB; by what is held it is 2.349 - 0.182 = 2.167 GiB. Where both arms fit, that arithmetic was measured (section 6: Living Room 3, fall 0.330 GiB, tables 0.381, sparse form 0.062).
