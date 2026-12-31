# Baselines on common scenes: protocol

Written 2026-12-31, before any run on a sealed condition. Owner's order of the same day: "일단 피어 세션들에게 양해를 구한 다음, 5080을 받아 베이스라인들을 싹 다 돌려보자고. 이건 실제로 figure 및 table에 들어갈 확률이 높으니 결과 오염 나지 않게 잘 해." Worklog 163 (number provisional). It measures the other methods; ours is run later on the same conditions by the same scripts. No threshold is set here and no verdict is given. Changes after the first sealed run are added at the end, with the reason, and never replace text.

## 1. Conditions

- **Scenes:** the Dining Room of the DNR release (512 x 512, five groups of things move); the Spaceship (640 x 360, the ship rises and turns), the same among 16 coloured pillars, and that with floor and backdrop of reflectance .5. The scenes' own materials, lights and pixel filter (tent).
- **Sealed:** two motions (`m1`, `m2`) and one camera (`c1`) for each family of scenes, drawn once by `conditions.py` from seed 20261231 under a rule of geometry alone; the first draw was valid for both cameras. Tables and figures take these. The three Spaceship scenes share motions and camera.
- **Development:** the motion and the camera on which every method of this project was tuned (`dev`, `own`). Settings are chosen there, earlier numbers are checked there, and it is shown only as such.
- How far things go is fixed by the scenes and not drawn: the ways of the DNR release in the Dining Room, a rise of .3 and a turn of up to 30 degrees in the ships. Both lie inside the placements that our own generators were trained on, which has to be said where ours is compared; moves beyond that range are not in this benchmark.
- 48 frames of motion after 192 frames of the same motion, in which caches and probes settle. Scored: every fourth frame, 12 in all.

## 2. Methods

| | program | settings |
| --- | --- | --- |
| Path tracing | DiningBench (D3D12), no cache, no Russian roulette | 1, 2, 4 .. 128 samples a pixel |
| NRC, SDK v0.15 | the same program with the cache; it learns in every frame, and that is in its time | 1 .. 128 samples; the cache's settings by rule 2.1 |
| DDGI, RTXGI 1.3.7 | the same program (TransGI reproduction, batch 69), Dining Room only; the light straight from the environment is path traced | 8 x 8 x 8 probes, 256 rays each; A: NVIDIA's settings, B: linear storage without thresholds; 1, 4, 16, 64, 150 direct samples |
| TransGI | our reproduction as it is called the baseline there (its batch 71: `transgi/baseline.py`, model `t015_leaky_seed0`, trained on the scene at rest), its real-time path, Dining Room only | one camera sample a pixel for the indirect light, 1, 4, 16, 64, 150 direct samples traced by Mitsuba in the same process. Mitsuba's film spreads each of them over the pixels under the tent filter, which leaves less noise a sample than drawing its place by the filter, as DiningBench does |
| TransGI, put together | its indirect light (image and time) and the direct light of the DDGI program (image and time); no such program exists, and the row is always called so | 1, 4, 16, 64, 150 direct samples |
| ReSTIR PT Enhanced, others | added by an amendment before their first sealed run | |

Path tracing and NRC count 7 scattering events in the Dining Room, as its reference, and 16 in the ships, whose reference has 64; what that loses was measured (`events`, 2,048 samples of one pose): .03 to .05 % of the light, against at most .02 % either way with 64 events. The Dining Room runs in the program that was made and checked for it (`NRC_DiningRoom`), the ships in its successor (`NRC_Scenes`); on the development motion both give the numbers of 2026-12-28 and 29 again (PSNR within .05 dB, times within .4 ms). DDGI and TransGI were run there in the same way (150 direct samples: A 32.6 dB, B 33.2 dB, 20.1 and 20.3 ms; TransGI with 64: 32.4 dB, 24.6 ms, its indirect light alone 6.9 ms). The drawn camera was checked against Mitsuba on the development motion: E of 2,048 samples .0006 to .0021, .02 to .09 when shifted by one pixel.

**2.1 Settings of NRC.** Eight are tried in every scene (those of 2026-12-29: iterations, threshold, radiance, feature size), on the development motion, 64 samples, two seeds. Taken is the one with the least E (section 4) of the raw image, one rule for all scenes. The Dining Room's program has the feature size fixed (.01), so six are tried there. Everything tried is kept. No setting of any method is changed after that.

Taken on 2026-12-31, before the first sealed run (`settings.json`; all values in `settings_table.json`): Dining Room `base` (4 iterations, threshold .01, radiance 1, feature .01; E .00946), Spaceship `t03` (threshold .03; .05535), pillars `f05` (feature .05; .02995), pillars and floor `f05` (.02065). The first few of every scene lie within the spread of the seeds: raw E at 64 samples is mostly noise, and the settings differ more in E_64.

## 3. Runs

- Fixed copies of programs and scenes, with hashes (`C:/Projects/Baseline_Benchmark`). RTX 5080, driver 610.88, Windows 11; the card also draws the desktop. Alone on the card: both other sessions have agreed to stay off it, every run goes through the shared lock, and the programs on the card are listed before and after each run. A run beside another one is not used.
- **Images** and **times** come from different runs. Images: seeds 1 to 3, at 16 and 64 samples 1 to 8. A seed is a whole trajectory, warming up included.
- **Times:** no image is written; all arms of a scene in turns, forwards and backwards, five times over. Wall clock from the edit of the scene to the idle device, 48 frames; median and 95th percentile over the frames of all five. Clocks, temperature and power are written down with every run.
- Reference: Mitsuba 3.5.1, path tracing, two independent halves of 16,384 samples for every scored frame (4,096 on the development motion). On the development motion it agrees with the references used until now (light within .03 %), and the benchmark's path tracer with it (within .04 %).
- Dr.Jit's AtomicReduceLocal is off wherever Dr.Jit runs: on this card it sums float32 wrongly.
- Denoiser: OptiX of the driver, one frame at a time, albedo and normals from Mitsuba (1,024 samples, without noise: better than any method has them in a frame), on every run of every method. Its time is measured by itself; the making of the guides is not counted, which favours the baselines.

## 4. Measures

`score.py`. **E:** squared error in linear light relative to the reference's energy, cut at its 99.9th percentile, the noise of the reference taken out by its two halves. **E_64, E_8:** the same of blocks. PSNR and mean absolute error (sRGB, white at 1), SSIM, median pixel, light. The error that stays without noise: from products of independent trajectories (seeds 1 to 8). Flicker: rms of x_t - (x_(t-1) + x_(t+1)) / 2 on the shown image over a film, over the pixels whose albedo and normal change by less than .02 in the three frames. Means over the 12 frames; the spread over seeds is given. Scenes are never averaged.

Scripts: `conditions.py` (draw), `reference.py`, `plan.py`, `bench.py`, `transgi_run.py`, `choose.py`, `denoise.py`, `score.py`, `summary.py`; the sealed part in one go: `main.sh`.

## 5. What it cannot say

One card, one program for path tracing, NRC and DDGI, another for each further method: a time is that of a program. TransGI's holds about 4 ms of Python and Dr.Jit overhead by its own measurement. NRC and DDGI are NVIDIA's libraries in a renderer of ours, not the renderers of their papers. Two motions and one camera a scene.

## Amendments

**1 (2026-12-31, before the first run of ReSTIR PT Enhanced on a sealed condition): ReSTIR PT Enhanced.**

- Program: Falcor 9.0 (tag 9.0, 759aad03; the implementation by the paper's first author), our build with `../restirpt_enhanced/falcor9_benchmark.patch`. All four scenes, 1, 2, 4, 8 and 16 samples a pixel. Its time is taken like the others': from the edit of the scene to the idle device, visible surfaces and motion vectors included.
- Added to Falcor: Mitsuba's materials by its own formulas (Falcor's plastic is another model, and its importer drops two parameters), meshes as raw arrays, a camera jitter under the scenes' tent filter, a first seed. Its path tracer then agrees with Mitsuba in all four scenes (1,024 samples of one pose: light .998 to 1.000, E_64 .000004 to .00003), and at rest the mean of 512 frames is the same with and without reuse (E_64 .00001 to .00002).
- Changed in Falcor: scripts can set the options that only its window offered; with several samples a pixel that sees the environment no longer grows brighter from frame to frame (a defect of the release).
- Setting: eight are tried in every scene on the development motion with 1, 4 and 8 samples (`plan_restir.py`). `base` renews reused paths in scenes that move (`temporalUpdateForDynamicScene`; the release has it off, and light then lags behind the motion). Taken is the one with the least E of the raw image among the runs that take no longer than NRC at 64 samples with its setting.
- Runs: seeds 1 to 3, at 1 and 4 samples 1 to 8; films and times as for the others. Its times are taken in a session of their own after the others'; path tracing at 16 and 64 samples is timed again in it, to show that both sessions agree.

**2 (2026-12-31, before the first run on a sealed condition of this scene): the living room (LR3).**

- The scene as this project trains on it (`results/coflo140a/from69/scene_lr3_local/scene_local.xml`): 640 x 360, box filter, path depth 16 (15 events in every method), a round lamp, white walls, no environment. It lies in a folder of its own with the same structure (`C:/Projects/Baseline_Benchmark/lr3`); everything above holds for it, unless it is said here.
- `conditions_lr3.py` (seed 2026123101) draws two sealed motions and one camera, and also the development motion, for nothing was ever tuned on a motion of this scene. Table, sofa, picture and plant move inside the ranges in which our generators are trained. Left out are places that make no sense: the vase stands still (elsewhere it goes through its shelf or hangs in the air), the plant stays on its table, and a motion in which table and sofa touch is drawn again (dev 3, m1 2, m2 3 draws).
- Path tracing and NRC: a copy of the program of the ships (`src_lr3`) that reads nine numbers a frame, the index of refraction of each plastic (the floor has 1.25) and pictures. A shadow ray ends .09 % of its length before the lamp, as in Mitsuba; with the .01 % of the ships' program the round lamp hid up to 3 % of its own light from things near it. The ships have flat panels and small lamps, and their path tracing agrees with Mitsuba within .04 % of the light. Against Mitsuba here: light 1.0004, E_64 .00002 (2,048 samples); Falcor: .9999, .00003.
- Settings of NRC and of ReSTIR PT Enhanced by the same rules on the scene's own development motion. DDGI and TransGI are not run on it in this round.

**3 (2026-12-31, after the runs of stage 1 and before the first sealed run of ReSTIR PT Enhanced).**

- **TransGI with a denoiser was at a disadvantage that is ours, not its.** Its direct light went through Mitsuba's film, which spreads a sample over the pixels under the tent filter; neighbouring pixels then share noise, and OptiX takes that for a part of the image (16 samples: 30.8 dB with OptiX, the same method with direct light from the D3D12 program 32.7). It is run again on all conditions with samples whose place is drawn by the filter and that count for one pixel, as DiningBench does it (`transgiD`). Both are kept; with OptiX the new one is the one to read. Nothing else of TransGI changes.
- **ReSTIR PT Enhanced, two more settings.** Falcor gives all samples of a frame the same place in the pixel, so more samples do not smooth edges. `sub` and `sub3` (`spatialIterations` 3) take n samples as n frames of Falcor at one pose, each with a jitter of its own, averaged on the card; all n are in the time. They are tried beside the eight by the same rule, on the development motion. All ten are tried with 4, 8 and 16 samples instead of 1, 4 and 8: Falcor makes its shaders anew for every number of samples, and 1 sample is never the best that fits into the time.
- **All runs of Falcor on a scene come from one process** (`../restirpt_enhanced/falcor_batch.py`) that has made all its shaders before the first run. A run still is 240 poses from the first on, with a seed of its own; the 192 before the counted ones let the history forget the run before. Times are taken alone on the card, the numbers of samples in turns, five times over.
- In tables the error that stays without noise is that of images that are not cut at the 99.9th percentile (`_open` in `stay.json`): cutting removes light of noisy images, which left an error even to path tracing.
- **Taken by the rules, before the first sealed run** (`settings_restir.json`, `settings_restir_table.json`; living room: `lr3_*.json`): ReSTIR PT Enhanced: Dining Room `center3` (E .101, 19.6 ms), Spaceship `sub` (.208, 15.1 ms), pillars `sub3` (.140, 11.7 ms), pillars and floor `sub3` (.100, 12.1 ms), living room `sub3` (.088, 16.3 ms). NRC in the living room: `r10` (radiance 10; .0091, 16.4 ms). In the Dining Room and the Spaceship the rule passes over `sub3` because only powers of two are tried; there `sub3` is run too and shown by its own name (`restir3`).
- The build of Falcor was checked for speed: shader execution reordering is on; its path tracer takes 6.8 ms for 16 samples of the Spaceship, the benchmark's 5.4.

**4 (2026-12-31, after all runs; nothing was run again): a defect of the living room.** The back of the wall shelf (`WhitePaint_0001`) lies in the plane of the wall, z = 0. Which of the two a ray meets is left to the renderer, and their materials differ: on one end of the shelf Mitsuba and Falcor show the shelf, the benchmark's program the wall, 20 % darker. The reference has Mitsuba's choice, as our own renderer will have, for it loads the same scene. `coplanar.py` scores the scene without the pixels concerned (7.9 %, by geometry). The order of the methods does not change; path tracing and NRC lose the most by it. Tables keep all pixels and say so.

**5 (2026-12-31, 19:50, before the runs it is about).** The owner, on the results: "돌려", taken as: the living room again, ours, and the baselines that are left.

- **Ours** (`ours_run.py`, `plan_ours.py`): the renderer of `coflo/` as it is by default at 27b14141 (unchanged since), on the four scenes that have weights and a Reconstructor. Four rows, all shown, none chosen by a sealed result: with the learned generator and without it, each through the scene's own Reconstructor and, instead, through OptiX like the others. 1, 4, 8 and 16 samples, fixed here; seeds 1 to 3, at 4 and 16 samples 1 to 8. Weights: Dining Room `coflo141b/dining_nofit_1` (2cb1847c; its Reconstructor is older than the present partition), ships `coflo140e/trained/{original,pillars,floor}_many_1` (1f04cd72, 271a514a, eaea453e) and `coflo162/three/reconstructor_*` (2278464c, 4eef4b0c, bd2f753d). The sealed motions lie inside of what the generators were trained on (ships: 1 to a side, .6 up, any turn). None of the sessions that made them has used the sealed motions or camera. The renderer is timed once the light past the standing shapes is gathered (57 builds or more); it keeps nothing else from frame to frame, so a run begins 12 frames before the 48. Clock: from placing the objects to the idle device.
- **Living room:** its shelf (`WhitePaint_0001`) stands 1 mm off the wall (`mended.py`, `lr3m/scene/scene_lr3_shelf.xml`, sha256 ef7ec8fd); motions, camera and settings as before. All methods are run again on it, and it takes the place of the first scene in tables. Ours follows when weights for this scene are there.
- **Times of path tracing:** its timed runs wrote every frame to the disk, against section 3; the clock stood still meanwhile, and against runs that wrote every fourth frame the difference is .1 to 3.2 % from 16 samples on, up to 16 % at one sample. All are timed again without images; the first ones are kept in `runs/time_written`. No other method wrote any.

**6 (2027-01-01, 01:50, before the runs it is about).**

- **Ours in the living room:** carrier and generator made for the mended scene (`results/coflo140d/shelf`, 8ad2be96, 912349d8; worklog 140D, 7) by the session that trains, without sight of a sealed result. The scene has no Reconstructor, so ours goes through OptiX there and is shown as such.
- **DNR:** the released code and its trained model of the Dining Room (010d39a), in that scene only; 1, 2, 4 and 8 samples, of which each asks the network once. The model also takes the colour of the walls and the turn of the environment, set to those of the scene; the first at .01 of its range and not 0, by the least E on the development motion among 0, .01, .03 and .06. Its hash grids run through a build of tiny-cuda-nn for an older card, so that its times are upper bounds.
- **NeLT and NIRC are not run.** NeLT's reproduction has its own scenes only; NIRC would need our materials in another version of Falcor.
