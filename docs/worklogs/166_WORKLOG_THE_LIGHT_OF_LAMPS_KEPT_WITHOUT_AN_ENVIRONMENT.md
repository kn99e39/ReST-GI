# WL166 — The light of lamps kept without an environment

Append-only record. A new number: the second piece of work that worklog 164 (section 4.5) named, independent of 165. The owner classifies.

- Date: 2027-01-02, 15:35 to 16:35. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`; one program at a time through `results/coflo150a/gpu.sh`, each under a bound of 30 GB on its memory.
- Authority: the owner, 2027-01-02: "code 변경, 실험, commit 금지는 이제 없앤다 ... 이제 실제로 가설을 구현하고 검증할 차례다", and "무슨 파일이던 우선 네가 최상위 관활권을 가진다" (the renderer had been another session's; that session holds its edits of `coflo/` until told).
- **What kind of progress this is: Runtime Optimization.** The formulation, the states and the estimator are what they were. Nothing of the learned Global factors is reused more or less than before: their selective update is not touched.
- **A default changes:** a scene without an environment, traced by the kernels with its source state from points, now has its light in two parts (`FirstHitRenderer(sky="auto")`), and with that the light past the standing shapes, the rays that bring it, a build's share of the points and the steps beside each other. `sky=None` gives the former way.
- Code: `42bac9e5` (measured on its `coflo/` as a working tree on `235e05ed`; the test of a moving lamp was added after the measurements). Evaluation: `evaluation/166/`. Scripts: `experiments/coflo166/`. Raw data: `results/coflo166/` (not tracked).

## 1. What was wrong

`FirstHitRenderer._take_sky` made the maps of the sky only for a scene with an environment, and everything that keeps the light of the sources was made with them: `StandingLight`, `KeptRays`, the kept answer of lobed patches (`Stood`), the limit of 2^21 points a build, the source state and the camera in streams beside the build. In Living Room 3 (one lamp, no environment) every one of 9,268,992 points asked the lamp at every build: 35.7 ms of a frame of 59.

None of this needs a sky. `light now = light past the shapes that stand - what the moving shapes take of it` holds for any emitter, and under an environment the kept light already included the lamps that stand.

## 2. What was built

An environment is one kind of light; a scene without one gets a light in two parts all the same, whose sky sends nothing.

- `coflo/physical/sky_light.py`: `SkyLight` no longer refuses a scene without an environment. `has_sky` says whether there is one; without it there is no sun, the sky's map is empty, and the emitters are chosen as before.
- `coflo/transport/sky_map.py`: with `has_sky` False a `SkyMap` sends no ray to the sky (`rays` = `fine` = 0), looks at no field, cuts no patch into parts and makes no map.
- `coflo/transport/standing_light.py`, `kept_rays.py`: the passes and the builds ask rays to the emitters alone there; the sums for maps are left out.
- `coflo/rendering/first_hit.py`: `_take_sky` refuses only a scene without any light; the camera is given no map where there is no sky, so it asks every emitter itself, exactly as with `sky=None`.
- Tests (`tests/test_coflo_sky_map.py`): the light without an environment; no ray to a sky that is not there; `now = stood - taken` ray by ray to the bit; the kept rays bring the state of rays asked anew to 2e-5; in the mean it is the light of a source that asks every emitter; the renderer's camera asks the same rays as with `sky=None` (its own light equal to 1e-6) through three edits.

Not built, and not needed: another architecture of the source cache. The four parts that the review listed (emitter, visibility that stands, visibility that moves, the receiver's pose) were in the code already; only the gate was in the wrong place.

## 3. Living Room 3

The scene of worklog 163 (`scene_lr3_shelf.xml`, 7,152 patches, carrier and generator of `results/coflo140d/shelf`), 640 x 360, 4 samples, the generator, no denoiser; the sofa moving by a centimetre a frame, or the table turning by two degrees; medians of 26 frames after 80 builds, by which the light that stands is gathered (64 passes).

### 3.1 Time, with the four changes apart

The review asked that the changes be kept apart, since they are of different kinds. One process, the sofa moving, steps by `update()` without a view, one after the other:

| how the lamp's light is asked | kind of change | points a build | source, ms | frame, ms |
| --- | --- | --- | --- | --- |
| every point anew (before) | | 9,268,992 | 35.7 | 59.4 |
| the light past the standing shapes kept; every ray of what stands asks what moving shapes take | a result reused | 9,268,992 | 32.3 | 57.4 |
| .. only the rays that a moving shape's box can stop ask | visibility asked where it can change | 9,268,992 | 26.6 | 51.8 |
| the rays that bring light kept one by one | the same, ray by ray | 9,268,992 | 5.8 | 29.1 |
| .. at a build's share of the points (**the default now**) | fewer samples | 1,980,288 | **2.4** | **25.8** |

Each way in a process of its own (the five in one process come near the card's memory, and the streams then lose time):

| | sofa: frame, ms | .. steps beside each other | table: frame | .. beside | torch at most |
| --- | --- | --- | --- | --- | --- |
| every point anew | 59.0 | 59.3 | 59.1 | 59.3 | 7.7 GB |
| kept, every point | 29.0 | 28.6 | 29.4 | 35.6 | 9.6 GB |
| kept, a build's share (the default) | **25.8** | **25.4** | **25.7** | **25.4** | 8.7 GB |

- Kept by default: 2.03 million rays that bring light (373 MB with the light that stands); a build finds 165 thousand of them near a moving shape's box and 132 thousand stopped.
- The fourth kind of change, the streams, is worth 0.4 ms here (25.8 to 25.4): the source state that now goes beside the build is short. Before, nothing went beside it (59.0 and 59.3).
- The 35.6 ms with the table turning and every point kept is one run; not looked into.
- What is left of a frame: relation 8.1 ms, poses and relation's rays 6.1, responses 2.6, the edit and the image about 2.5, source state 2.4, generator 1.5.

### 3.2 Is it the same light

The source state as the renderer asks it, flux per patch (and per patch and direction bin; and where on a patch the light lies), against the mean of N builds that ask every point anew with numbers far apart. If both estimate one light, the difference falls with N to the noise of those means. Lit patches; the sofa at rest (moved by 12 cm the numbers are the same within 0.02):

| way | patches | light | by patch, N = 6 / 24 / 96, % | noise of the means of N, % | by patch and bin, % | place on the patch |
| --- | --- | --- | --- | --- | --- | --- |
| kept, a build's share | what stands, 2,622 | 1.0000 | 0.32 / 0.16 / 0.10 | 0.37 / 0.14 / 0.07 | 1.58 / 0.70 / 0.44 | .0025 / .0017 / .0013 |
| kept, every point | what stands | 1.0000 | 0.32 / 0.16 / 0.09 | | 1.58 / 0.70 / 0.43 | .0016 / .0009 / .0005 |
| kept, the light that stands over 512 passes | what stands | 0.9999 | 0.33 / 0.16 / 0.10 | | 1.53 / 0.67 / 0.40 | .0025 / .0017 / .0013 |
| kept, every point | the sofa, 251 | 0.9999 | 0.17 / 0.09 / 0.10 | 0.24 / 0.09 / 0.05 | 0.35 / 0.32 / 0.37 | .0013 / .0008 / .0009 |
| kept, a build's share, 12 builds | the sofa | 0.9993 | 0.87 / 0.87 / 0.87 | | 2.72 / 2.66 / 2.67 | .0086 |
| kept, a build's share, 96 builds | the sofa | 0.9999 | 0.64 / 0.63 / 0.63 | | 2.22 / 2.17 / 2.18 | .0073 |

- **On what stands the kept light is the light asked anew, down to the noise of the comparison** (0.10 % at 96 builds, whose own noise is 0.07 %), with every point or a share of them, with 64 passes or 512. No lag: what the sofa takes is asked at every build.
- **On the thing that moves, every point asked: the same** (0.10 %).
- **A build's share of the points is not noise alone.** On the sofa's patches a build is 3.7 times as noisy (two halves of six builds 1.27 % apart against 0.34 %), and a part does not average out: 0.63 % after 96 builds, where their noise is about 0.3 %. The cells that a patch asks are the same at every build, one in four or nine: a coarser grid of the same points. The flux of the sofa as a whole is right (0.9999).

### 3.3 The image

The sofa moved by 12 cm after it has been moving; 16 x 16 samples, the same numbers of the camera in every way, against every point anew:

| | light | pixels, % | blocks of 8 x 8, % | shown, dB | largest block, shown range |
| --- | --- | --- | --- | --- | --- |
| every point anew, another seed | 0.9999 | 0.04 | 0.03 | 78.0 | .0013 |
| kept, every point | 0.9999 | 0.03 | 0.02 | 80.9 | .0006 |
| kept, a build's share (the default) | 0.9999 | 0.04 | 0.04 | 74.2 | .0034 |

The image is the same within what two askings differ by; the share of the points shows as a largest block of .0034 against .0013.

### 3.4 Other scenes

- With an environment nothing changes: the default arm of the Spaceship among pillars, before and after the change, agrees to 1.2e-7 at every pixel (worklog 165).
- All tests of `tests/`: see section 6.

## 4. What it means for the plan

`docs/plans/ROOM_LIT_BY_LAMPS_FRAME_TIME.md` had this as its steps 2 and 3; it now holds what is left. LR3's frame is 25.8 ms where the Spaceship among pillars, with more patches, takes 22.5: the aim of that plan, a frame in the range of the other scenes, is met but for the relation (8.1 ms) and the poses (6.1 ms).

## 5. Limits

- One scene with one lamp that stands. Several lamps, and a lamp that moves, are covered by the small test scene (two emitters, one of them among the moving shapes: section 6), not by a measured room. BMW27 was not run.
- The sealed motion of worklog 163 and its OptiX pass were not run: these are development measurements with one object moving, not the benchmark's frame. Its recorded 62.8 ms is of all groups moving.
- The state was compared by patch, by bin and by the mean place of the light on a patch. Cell by cell it was not.
- A brightness of the lamp that changes still asks everything anew (an edited emitter makes the scene for kernels again); keeping visibility apart from radiance is not built.
- When a thing that stood begins to move, the light that stands is gathered again: 8 passes at once, one more a build up to 64. The cost of that first frame was not measured.
- Frame times are medians of one run each.

## 6. Tests

All 66 files of `tests/` pass on the code of this record: 620 tests, no failure, no error.

- 53 files, 484 tests, in one process (`experiments/coflo166/all_tests.py`, `results/coflo166/all_tests.log`); the other 13, 136 tests, each in a process of its own (`all_tests.sh`, `rest_tests.log`).
- Why two runs: all files in one process ended in the middle of the 54th file (the memory of the files adds up; the process has a bound of 30 GB), and in that process four tests of `test_coflo_playground_rooms` met a stand-in backend that another file had left behind ("no checkpoint"). By itself that file passes. `all_tests.sh` runs every file in a process of its own and is the way to use.
- `tests/test_coflo_sky_map.py`, 42 tests, among them the changed and the new ones of section 2 and one of a lamp that moves without an environment (its light asked anew at every build: 0.6 % by patch from the mean of 32 askings; after the lamp has gone elsewhere 0.7 %, where the light of before is 8 % off).

## 7. Files

- `coflo/physical/sky_light.py`, `coflo/transport/sky_map.py`, `standing_light.py`, `kept_rays.py`, `coflo/rendering/first_hit.py`; `tests/test_coflo_sky_map.py`.
- `experiments/coflo166/`: `source_time.py` (the five ways), `same_light.py`, `image_check.py`, `report166.py`, `all_tests.py`, `run.sh`.
- `docs/Architecture.md` (camera readout; the table of what depends on what; order of the steps), `docs/heuristics.md` (section 4), `docs/plans/ROOM_LIT_BY_LAMPS_FRAME_TIME.md`.

## Added 2027-01-02, 17:45: the owner's decision

Asked whether a build's share of the points stays on patches that move (a fixed 0.6 % of their flux, 25.8 against 29.0 ms a frame): "결정 자체는 성능을 더 중시하도록 해. 네 목표는 결국 동시간대에서 baseline 대비 더 뛰어난 품질을 얻는거니까." It stays: the image is the same within what two askings differ by. `docs/heuristics.md`, section 4, and the plan for the room lit by lamps say so.
