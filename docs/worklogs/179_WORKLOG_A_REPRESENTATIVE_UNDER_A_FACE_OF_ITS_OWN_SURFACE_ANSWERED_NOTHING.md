# WL179 — A representative under a face of its own surface answered nothing

Append-only record. A new number: a defect of `coflo/physical/mesh_scene.py` that worklog 159B met on Lego and left to the session that has `coflo/`. The owner classifies.

- Date: 2027-01-02, 19:28, to 2027-01-03, 01:00 (interim: list i of worklog 166A waits for the card), in five attempts: the first (01-02, 18:2x) was cut off after its probe, which is used (`results/coflo179/probe.json`); the second and third ended when the PC stopped with a blue screen (21:32 and 22:18); the fourth finished the tests, made the package and ended at about 23:04 before it was committed; the fifth (01-03, from 00:38) read the raw data, the repair and the test again, changed no number of this record, and closed it. What was taken again after the stops: section 4.3. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`; one program at a time through `results/coflo150a/gpu.sh`, each under a bound of 30 GB on its memory, torch at most 85 % of the card.
- Authority: the owner's directive of 2027-01-02 (`evaluation/164/sources/00_directive.txt`) and "계속 진행 부탁해"; the item was given to this working tree by the optimisation session's controller.
- **What kind of progress this is:** the repair of a defect at setup. No frame is faster or slower, no state, no estimator and no learned factor changes. Neither Runtime Optimization nor Global Factor Selective Reuse.
- **A default changes, in one case only:** `MaterialGroups.representatives` no longer gives a patch whose response is zero where another candidate of the group answers. Every representative that answered before is the same one, to the bit. `answering=False` is the former function.
- Code: `e1db7ce2` (on `eba26ba3`; branch `worktree-wf_ff805404-069-2`, which continues `60e1d7f8` of the branch `worktree-wf_631177d4-bb4-3`: the repair, the test and the scripts are that commit's; the measurements of sections 2 and 4.1 ran in that working tree on the same `coflo/`). Evaluation: `evaluation/179/`. Scripts: `experiments/coflo179/`. Raw data: `results/coflo179/` (not tracked).

## 1. The defect

`MaterialGroups.representatives` chooses, for every material, the patch at whose centre the response of the material is compiled. It drew up to 16 of the group's largest patches in a seeded order and took the first whose probe ray lands on the patch's own surface (`_lands`).

On Lego (carrier `results/lego/kept_141b/carrier.pt`, 8,575 patches), group 6, the sand-coloured one-sided diffuse material of the base plate, seed 7, that is patch 3984, and the response compiled there is zero (sum of the spectrum 0; at the next candidate, patch 4041: 242.9 with 64 directions a node; `probe.json`). Nothing said so: the plate's state was zero and the first picture of worklog 159B had 19.0 dB. `experiments/coflo159/lego.py` works around it by asking for 16 representatives and taking the first that answers.

## 2. The cause

The probe ray of a compilation (`coflo.physical.response_sampling.point_response`) starts 1e-3 above the patch's centre (scene units; Lego's plate is 0.89 by 1.60) and goes down along -n.

- Under the centre of patch 3984 the mesh `sand` has two triangles: number 11849, the plate's top (area 0.689, faces up: the patch's own), and number 25218 (area 0.0002, faces down) 6.1e-7 above it: the underside of a part that rests on the plate. Both are in one mesh, so both are the patch's own surface (`doubled.json`).
- The ray meets the upper one first (after 0.999391e-3), from behind. `_lands` asks only whether the hit is on the patch's surface: it is.
- The material is one-sided. `point_response` lets a direction through where it lies on the front of the hit's shading frame (`wi.z > 1e-7`); here none of the patch's directions does. Every direction is refused and the compiled response is zero.
- The same holds for patches 3989 and 4881, the 6th and 12th candidate (triangles 74697 and 39098, 6.0e-7 and 5.4e-7 above the face below).
- These faces are not twins of the plate's triangles (the same three corners, turned): of those the mesh has 58 of 147,690. They are faces of other parts that lie on the plate.

How common it is on this carrier (`plate.json`, all patches asked):

| surface (one-sided, with a surface response) | patches | land on their own surface | of them silent | large enough to be drawn | of them silent |
| --- | --- | --- | --- | --- | --- |
| `sand` (the plate) | 958 | 944 | 235 | 154 | 31 |
| `gray` | 1,158 | 1,054 | 42 | 26 | 0 |
| `black` | 1,179 | 1,075 | 7 | 75 | 4 |
| `brown` | 244 | 214 | 5 | 40 | 0 |
| `light_brown` | 196 | 169 | 3 | 9 | 0 |
| all five | 3,735 | 3,456 | 292 | 304 | 35 |

A fifth of the plate's large patches are silent: with one representative a material, about one seed in five gives a zero response for it. The 2,672 patches of the yellow parts' boundary that land are all silent, as they should be: a null surface, whose light the medium carries.

A two-sided material answers on either side (`facing` turns the frame), so it cannot be silent this way: none of the 1,941 patches of the three two-sided surfaces that land is.

## 3. The repair

`coflo/physical/mesh_scene.py`:

- `MaterialGroups._answers(patch, q, directions=64)`: the response itself, asked as a compilation asks it (the same probe ray, `facing`, the adapter's own response in importance mode) at 64 directions of the patch's side for all candidates at once. True where any of them gets light. No number of a generator is used: the directions are a fixed lattice, the sample numbers a fixed stream.
- `representatives(..., answering=True)`: the order is now: candidates that land and answer, then those that land and are silent, then those that do not land; inside each kind the seeded order as before. The numbers drawn for the candidates are untouched.
- `self.silent`: the groups whose first representative answers nothing (a material that reflects nothing, a null surface; or no candidate that lands shows its front), beside `self.unverified`.
- `answering=False`: the former order.

Why a pick that answered stays the same: if the first k candidates that land all answer, they are also the first k of those that land and answer. Where no candidate answers, the order is the former one.

Why the response is asked and not the side alone: whether the hit shows its front at the patch's normal is not the same thing. On Lego one candidate of the black material has the patch's normal behind the hit's shading plane and still answers at part of its directions (`probe.json`, group 0, fifth candidate); by the side alone it would have lost its place.

**One new hand-set value:** 64 directions in `_answers`. The defect silences all directions at once, so one would find it; 64 so that a patch that answers on part of its side is still found. Checked against 512 drawn directions: section 4.

## 4. Rejection condition and result

**Stated before the deciding numbers were seen** (mine: worklog 164 names none for this repair; `results/coflo179/PROGRESS.md`, 19:35): the repair is rejected if (a) on any carrier in force a pick whose response was not zero becomes another pick, (b) a group that has a candidate which lands and answers still gets a representative whose response is zero, (c) the new test does not fail on the code before the repair, or (d) a test file that touches `mesh_scene` fails after the repair and passed before.

### 4.1 The picks on the carriers in force

`picks.py`, one process a scene, only the scene, its carrier and its groups loaded (BMW27 fits so). `before`: the function of `eba26ba3`, word for word (`before.py`). Seed 7 is the seed with which every scene's script compiles; seeds 0 to 3 were run beside it. For every pick of `before` the response was asked at 512 drawn directions.

| carrier | patches | materials | picks that differ, seed 7 | of them with a response before | picks without a response before | `answering=False` = before, to the bit | seeds 0 to 3: picks that differ | kept responses (zero) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Living Room 3, `results/coflo140d/shelf` | 7,152 | 11 | none | 0 | none | yes | 0 of 44 | 11 (0) |
| Spaceship, `results/spaceship/three/original` | 4,516 | 11 | none | 0 | group 7, `BlackBSDF`: reflectance 0 | yes | 0 of 44 | 10 (1: group 7) |
| Spaceship among pillars, `.../pillars` | 8,228 | 27 | none | 0 | group 7, `BlackBSDF` | yes | 0 of 108 | 26 (1: group 7) |
| .. floor of 0.5, `.../floor` | 8,228 | 27 | none | 0 | group 7, `BlackBSDF` | yes | 0 of 108 | 26 (1: group 7) |
| Dining Room (carrier made at load, settings of `results/coflo141b/dining_nofit_1`) | 4,107 | 15 | none | 0 | group 2, `NoneBSDF`: reflectance 0 | yes | 0 of 60 | 15 (1: group 2) |
| BMW27 without glass, `results/coflo140d/kept` | 17,757 | 19 | none | 0 | none | yes | 0 of 76 | 19 (0) |
| Lego, `results/lego/kept_141b` | 8,575 | 10 | group 6: 3984 -> 4041 | 0 | group 6 (the defect); group 8, a null surface (the medium's boundary) | yes | 0 of 40 | 8 (0) |

- **No pick that answered changes, on any of the seven carriers, with any of the five seeds** (600 picks). The one pick that changes is the defect.
- The groups that are silent before and now reflect nothing by their scene file (`BlackBSDF` and `NoneBSDF`: diffuse, reflectance 0, 0, 0). Their kept responses are zero and stay so; worklog 159B had found the same.
- Lego asks for 16 a group: the 16 patches are the same, and the first that answers among the former ones is the first now in every compiled group. So the kept response of group 6, which `lego.py`'s workaround compiled at patch 4041, is the response of the representative now.
- No kept weight, response or record is made from another patch than before.
- The 64 lattice directions of `_answers` against 512 drawn ones: the same answer at all 8,505 candidates that land (7 carriers, 5 seeds).

### 4.2 What it costs

The function runs once, when a scene is set up; no frame calls it.

| | LR3 | Spaceship | pillars | floor | Dining Room | BMW27 | Lego |
| --- | --- | --- | --- | --- | --- | --- | --- |
| former, ms | 167 | 189 | 476 | 499 | 367 | 505 | 114 |
| now, ms | 513 | 611 | 1,570 | 1,581 | 1,116 | 2,859 | 382 |

Medians of five calls. Two runs of the same scene file (pillars and floor, whose materials and meshes are the same but for a reflectance) differ by 5 % (476 and 499) and by 1 % (1,570 and 1,581). Memory: nothing is kept; the largest launch is 16 candidates x 64 rays.

### 4.3 Tests

`tests/test_coflo_representatives.py` (new, five tests) writes a scene of four meshes: `paint` (one-sided): a plate of 4 by 4 that faces up, with a sheet of the same mesh 1e-6 above its larger part that faces down; `both`: the same two sheets with a two-sided material; `chalk` (one-sided): a plain sheet; `coal`: a sheet that reflects nothing.

- `test_the_scene_has_the_defect`: most patches of the plate land on their own surface and get no light; none of the three other materials has such a patch.
- `test_a_representative_answers_where_the_group_has_a_patch_that_does`: seeds 0 to 7; the response that a compilation asks at the representative gives light (256 directions).
- `test_several_representatives_answer`: the same for three a group.
- `test_a_pick_that_answered_is_the_same_pick`: every representative of `answering=False` that answers is the representative now, to the bit (patch, point, scale); only a silent one gives way.
- `test_the_order_is_the_former_one_within_each_kind`: with all candidates asked for: those that answer in the order they had, then the silent ones in the order they had.

| code | tests | failures | errors | file |
| --- | --- | --- | --- | --- |
| before the repair (`eba26ba3` with the new test file) | 5 | 2 | 3 | `results/coflo179/tests_before.log` |
| repaired | 5 | 0 | 0 | `results/coflo179/tests/test_coflo_representatives.log` |

Before the repair the two tests that need nothing new fail on the assertion itself ("paint, seed 0: the representative, patch 193, answers no light"); the three others stop at what the old code does not have (`answering=`, `_answers`).

**Every test file that touches `mesh_scene`**: the 17 files of `tests/` in which the name occurs, and `test_coflo_hit_address`, each in a process of its own on the repaired code (`results/coflo179/tests/<file>.log`, gathered in `tests_after.log`):

| file | tests | failures | errors |
| --- | --- | --- | --- |
| `test_coflo_angular_compile` | 6 | 0 | 0 |
| `test_coflo_cluster_relation` | 15 | 0 | 0 |
| `test_coflo_delta_chains` | 10 | 0 | 0 |
| `test_coflo_direct_source` | 6 | 0 | 0 |
| `test_coflo_even_packets` | 4 | 0 | 0 |
| `test_coflo_first_hit` | 16 | 0 | 0 |
| `test_coflo_first_hit_renderer` | 4 | 0 | 0 |
| `test_coflo_first_hit_tracer` | 11 | 0 | 0 |
| `test_coflo_hit_address` | 2 | 0 | 0 |
| `test_coflo_kernel_camera` | 15 | 0 | 0 |
| `test_coflo_light_kernels` | 9 | 0 | 0 |
| `test_coflo_links` | 31 | 0 | 0 |
| `test_coflo_medium_first_hit` | 6 | 0 | 0 |
| `test_coflo_reconstructor` | 11 | 0 | 0 |
| `test_coflo_records` | 8 | 0 | 0 |
| `test_coflo_representatives` | 5 | 0 | 0 |
| `test_coflo_scene_kernel` | 21 | 0 | 0 |
| `test_coflo_sky_map` | 42 | 0 | 0 |
| all 18 | 222 | 0 | 0 |

The other test files of `tests/` were not run. None of these 18 was run on the code before the repair (but the new one): none fails now, so part (d) of the condition cannot be met.

**After the two stops of the PC** (21:32 and 22:18; what was being written then may be damaged): every raw file of `results/coflo179` and `results/coflo166a` was read again at 22:45 (json parses, npz loads whole and is finite, every log has its last line, no NUL bytes). All were whole. Taken again: `test_coflo_kernel_camera`, which had run into its limit of 50 s at 22:16 without a result (24 s and 15 tests at 22:54, with a limit of 80 s), and `test_coflo_representatives`, run once more in the working tree of this commit (22:54). Eight of the test logs were written between 21:28 and 21:31 and between 22:16 and 22:18; they are whole and were not run again. The picks of section 4.1 were written between 19:40 and 19:56.

## 5. Verdict

Against the condition of section 4:

- (a) not met: no pick whose response was not zero becomes another pick, on seven carriers with five seeds (600 picks; `answering=False` is the function of before to the bit on all of them).
- (b) not met: on Lego, group 6, seed 7, the representative is patch 4041, which answers at all 512 directions asked; no group of any carrier that has a candidate which lands and answers has a silent representative (`silent_now` holds only the groups that reflect nothing and Lego's null surface).
- (c) not met: the new test file fails on `eba26ba3` (2 failures, 3 errors) and passes on the repaired code.
- (d) not met: 222 tests in 18 files pass.

**The repair is not rejected.** It costs 0.27 to 2.35 s more at the setup of a scene, once (section 4.2: 114 to 382 ms on Lego, 505 to 2,859 ms on BMW27), and no frame.

## 6. Limits

- "Has a response" is judged among the candidates, at most 16 of the group's largest patches. A group whose 16 candidates are all silent while a smaller or undrawn patch answers stays silent; it is then listed in `silent`, which nobody reads yet.
- A patch that answers at fewer than about one direction in 64 of its side could be taken for silent. None was met: 0 of 8,505.
- A candidate that does not land is not asked (its probe meets another surface); where none lands the first candidates are used as before, and the group is in `unverified`.
- The repair chooses another patch; it does not make the silent patches answer. On Lego their states stay what the compiled response and the spatial weights give them; whether such a patch is seen by the camera was not looked at (the ones found lie under other parts).
- `coflo.physical.response_sampling._probe_lobes` asks the lobe of every surface at the centre of its largest patch, without this check. On Lego the largest patch of `light_brown` (3811) does not land on its own surface and answers nothing, and the largest patch of `black` (920) does not land on its own surface (`plate.json`). By the code a surface whose probe gets no light keeps a lobe of infinity, and a probe that lands elsewhere reads what lies there; the lobes themselves were not read out here. Both materials are diffuse; what it would do to a glossy one was not measured. Not changed here.
- Seeds 7 and 0 to 3 only; the carriers that exist under `results/` today. The Dining Room keeps no carrier file: its carrier is made when the scene is loaded, with the settings of `results/coflo141b/dining_nofit_1`, and that one was used.
- BMW27: the scene without glass (`scene_bmw27_noglass.xml`, carrier `results/coflo140d/kept`), scene and groups only; no renderer was made of it.
- The test files were chosen by the name `mesh_scene` in their text. A test file that reaches the function through another module without naming it would not be among them.

## 7. Not done

- `experiments/coflo159/lego.py` still asks for 16 representatives and walks them; it is read-only for this item and gives the same result with the repair.
- No scene was rendered: the representatives of every kept carrier are the same, and Lego's kept response was already the one of patch 4041.
- `docs/Architecture.md` and `docs/heuristics.md` are the controller's.

## 8. Files

- `coflo/physical/mesh_scene.py` (`_answers`, `representatives(answering=)`, `silent`); `tests/test_coflo_representatives.py`.
- `experiments/coflo179/`: `picks.py` (before and after on a carrier), `before.py` (the former function), `probe.py` (the first attempt's: what the probe ray meets), `doubled.py` (the triangles at that place; host only), `plate.py` (all patches of Lego; the figure's data), `one_test.py`, `tests.sh`, `many.sh` (several runs under one taking of the lock), `first.py`, `run.sh`, `report179.py`.
- `results/coflo179/` (not tracked): `picks_*.json` and logs, `probe.json`, `doubled.json`, `plate.npz`, `plate.json`, `tests_before.log`, `tests_after.log`, `tests/`, `PROGRESS.md`.
