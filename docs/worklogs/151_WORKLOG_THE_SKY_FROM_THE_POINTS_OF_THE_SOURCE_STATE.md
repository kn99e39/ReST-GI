# WL151 — One sample a pixel: the sky from the points of the source state

Append-only record. A new number, since it changes how the first-hit camera finds the direct light of an environment; the number is provisional, the owner classifies.

- Date: 2026-12-28, about 10:50 to the afternoon. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server ("넌 5080 써").
- Authority: the owner, 2026-12-28: "그리고 우리 성능 테스트 할 땐 왠만하면 1spp로 부탁해. first-hit의 강점이 노이즈가 나타나지 않는다는 것이잖아 상대적으로? 그 강점을 최대한 살려보자."; and after the first pictures "해는 ray로, 하늘은 state에서 읽도록 구현 진행해보자."
- **What kind of progress this is:** image quality at one sample. Not runtime (a frame takes 3.7 ms more with the smallest patches flat, 4.4 more as it is), and nothing about the reuse of the learned Global factors. What is reused here is the light of the sources on the patches that stand. That reuse is exact: what the moving shapes take
  of it is asked at every build, ray by ray.
- Code: canonical (`coflo/`), branch `wl151_sky_from_source`, commit `3390385a`. An option, off by default: `FirstHitRenderer(sky="points")`. The training, the generator with position octaves and the Dr.Jit camera are the ten uncommitted files of worklog 140A, used as a copy, unchanged.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/151/`. Raw data and the scripts of the trials in `results/coflo151/` and `results/coflo150c/` (not tracked).

## 1. Result

The moving Dining Room of WL150 (48 frames, 512 x 512, one sample a pixel) against 1,024 path-traced samples; medians over the frames. A pixel is *visibly off* where the mean of its colours as displayed is more than 16 of 255 from the reference.

| % | path tracer, 1 sample | smallest patches flat: before | now | as it is: before | now | path tracer, 32 samples (4 frames) |
| --- | --- | --- | --- | --- | --- | --- |
| pixels visibly off | 71.4 | 26.7 | **6.2** | 26.6 | **6.2** | 9.1 |
| median pixel's error, of the image mean | 17.1 | 4.5 | **2.0** | 4.5 | **2.0** | 5.5 |
| root mean square error | 124 | 161 | **66** | 161 | **66** | 27 |
| relative L2 of 8 x 8 blocks | 11.6 | 14.6 | **5.6** | 14.6 | **5.6** | 2.3 |

32 samples take the path tracer about the time of our frame with the smallest patches flat (WL150B, section 7: 65 ms). By the pixels that are visibly off and by the median our one sample is ahead of it now; by the two L2 measures, which a few bright pixels decide, it is not.

The same without noise (1,024 samples of our own, 4 frames), which is what the maps of the sky are off by, beside what the pipeline is off by anyway:

| % | smallest patches flat: before | now | as it is: before | now |
| --- | --- | --- | --- | --- |
| pixels visibly off | 1.42 | 1.37 | 1.42 | 1.37 |
| relative L2 of 8 x 8 blocks | 2.82 | 2.85 | 2.85 | 2.89 |
| light | -0.17 | -0.20 | -0.15 | -0.18 |

| ms a frame, all five groups move, one sample (medians of 80 frames, awaited at the end of a stage) | smallest patches flat: before | now | as it is: before | now |
| --- | --- | --- | --- | --- |
| whole frame | 63.7 | 67.4 | 130.8 | 135.2 |
| source light, with the maps | 7.0 | 9.7 | 21.8 | 22.0 |
| image | 3.8 | 4.1 | 4.2 | 4.5 |

(Both ways in one process, pass about pass; the frames of WL150B were timed by another script, 64.5 and 131.0 ms.)

**Beside NRC.** Another session scored the images of the smallest patches flat by the measures of WL150 (`experiments/coflo150/equal.py`: cut at the reference's 99.9th percentile) against 8,192 path-traced samples, together with the Neural Radiance Cache it had measured on the same PC, scene and frames (0, 16, 32; `C:/Projects/NRC_DiningRoom`, outside of this repository). Its script was run again here on the final images and gave the same numbers. NRC's times are that session's; ours are the table's above. **Not at equal time:** our frame is 3.2 times as long as NRC's with 64 samples.

| % | median pixel | relative L2, pixels | relative L2, 8 x 8 blocks | light | ms a frame |
| --- | --- | --- | --- | --- | --- |
| first hit, 1 sample, before | 4.49 | 162.4 | 31.8 | -0.3 | 63.7 |
| **first hit, 1 sample, now** | 1.50 | 66.2 | 12.5 | -0.5 | 67.4 |
| NRC, 16 samples | 7.98 | 45.6 | 8.8 | -1.6 | 5.8 |
| NRC, 64 samples | 4.39 | 25.4 | 6.7 | -1.4 | 20.8 |

Without noise the first hit has 1.04 / 17.8 / 5.9 % at frame 0. By that session's regions of the image (rectangles set by hand) a third of the squared error of the pixels that is left at one sample lies on the window with its blinds, 8 % of the image, where a pixel shows either the sky or a slat; two thirds on the window, the ceramics on the table and the lamps together, 19 % of the image.

## 2. Where the noise was

Frame 6, smallest patches flat, against the same renderer at 2,048 samples (`results/coflo150c/one_sample.py`). Of the squared noise of an image of one sample the direct light at the first hit had 97.6 %, the emitters seen directly 2.3 % (edges), the read of the state 0.1 %. The one light sample asked an environment that sends 63 % of its light from a hundred-thousandth of the sphere: a third of the samples missed the sun, so a third of the sunlit pixels was dark; and of the samples of the sky 4 % met it (at the points of all patches), so a few pixels in the shade were far too bright.

## 3. What was built

1. **The environment in two parts** (`coflo/physical/sky_light.*`). A direction is the sun's where the luminance from there is above a level, else the sky's; every kernel decides by the same function, so estimates of the two parts add up to one of the whole. The level is given by a share of the sphere (0.001) that the brightest places fill.
2. **The points of the source state** ask one ray to the sun and one to the sky (four on patches that keep the direction; before: one ray in all, and 16). The rays to the sky are drawn by what their patch sees of each of 512 fields of the environment, asked once with 64 rays a field and again (four rays) for patches that moved. The source state is the same in the mean; its scatter from build to build is 0.3 of the former one's in the test scene.
3. **A map of every patch** (`coflo/transport/sky_map.*`): the irradiance of the sky at the 36 x 36 points, smoothed in three layers, each only as far as it stands out of its own noise: a plane, 7 x 7 nodes, 12 x 12 blocks.
4. **The light past the shapes that stand is kept** (`coflo/transport/standing_light.py`). Light adds up: what arrives at a point now is what arrives past the shapes that stand, less what the moving shapes take of it; for every ray, not only in the mean. The first part does not change while the same shapes move. It is gathered
   over 64 passes (one ray a point to the sun and one to the sky each; eight at once, then one at every build), for the source state as for the maps. The second part is asked at every build along the build's own rays: a ray counts where a moving shape is in its way and nothing that stands (3,757 of the 4,055 patches
   stand; at about 330 of them the moving shapes take anything in a frame). The patches of the moving shapes ask everything, as before. Nothing in this is out of date at any build, and no shape has to be named beforehand: one that moved once counts as moving from then on. A ray can ask the shapes of one kind alone since the meshes of a
   group have kinds (`ray_kernel.Group`, `scene_kernel`: STANDING, MOVING).
5. **The camera** (`coflo/rendering/kernel_camera.*`): its light samples at a read point ask the sun alone, four of them (no further camera ray); the diffuse part of the response reads the sky from the map; the glossy part takes the sky from the direction that is drawn from the material, whose ray was traced already. On chain surfaces nothing changed.
6. `image(1, seed, middle=True)`: the one ray of a pixel goes through its middle. Off by default. At frame 6, with the maps of one ray a build: visibly off 3.8 in place of 4.8 %, and between two images of the same state 3.1 in place of 5.9 % of the pixels change visibly.

**This is not to the letter what the owner was shown and asked for.** The pictures shown before had the sky read from the state, on its 5 x 5 nodes a patch. Built was the reading from the points that the source state is made of. The camera then goes on owning every path of one scattering, no state holds any of it, and the contract of `docs/Architecture.md` stands; and the light is less blurred: against 256 rays a point the 7 x 7 nodes of a state without noise are 14 % off (relative L2 at the read points; 1.3 % in the median: the error sits at edges), and the pictures shown had a bright rim along the edges of the left wall, whose mesh goes on outside of the room.

## 4. What was tried on the way

- *Maps of one ray a point, made anew at every build* (commit 92f9660e; `results/coflo151/one_ray_a_build/`). Visibly off 6.17 % at one sample, as now, and 1.39 % without noise. **The owner saw blotches on the walls without sun in an image of one sample** (relayed by another session, 2026-12-28:
  "기존에 한번 나타나서 해결했던 현상 같은데, State의 불안정성이 그대로 나타나는 모양이 발견되네?"). They were the noise of the maps: with another seed they lie elsewhere, with more rays a build they fade (that session's test, `results/state_floor/sky_blotches.*`; here the same by blocks). None of the measures of section 1 shows them. Relative difference of 8 x 8
  blocks to the camera's own sky at frame 0, root mean square: left wall above the light 3.2 %, right of the painting 3.5 %; now 1.4 and 2.1 %; with 64 rays a build, which take 1,129 ms, 1.4 and 1.7 %. The way of item 4
  of section 3 is what mended it; the source stage took 10.4 ms then and takes 9.7 now.
- *A long thin patch that goes through a wall.* The cord of a lamp goes through the ceiling, and its uppermost pixels in the room were as bright as the daylight above. The test whether something stands between two neighbouring points took points that lie further apart than two cells are wide for points of different pieces of a patch, and the cells of the
  cord are far longer than wide. It now goes by the distances of the points before and behind them.
- *Settings that hardly matter* (with the maps of one ray a build). The share of the sphere: 0.0001 / 0.001 / 0.01 give 4.9 / 5.0 / 7.7 % visibly off at frame 6. Two rays a point to the sky in place of one: no gain, 4 ms more. Rays to the sun: 1 / 2 / 4 / 8 give 9.0 / 6.4 / 5.0 / 4.5 %, for 0.3 ms from 1 to 4.
- *Smoothing*, on stored maps against 256 rays a point (median error at the read points, one ray a point): the nodes alone 11.3 %, shrinking block by block from the patch's mean 17 to 20 %, the three layers 6.7 %, with a fourth layer of single cells 7.3 % and the relative L2 twice as large.
- *Points behind a wall or under an object.* Without care for them 0.19 % of the pixels were visibly off without noise, 415 of these 494 on the rim of the left wall; with them left out 0.01 %. Then the largest part of a cut patch made the map, and a strip above the painting stayed noisy, because the painting hides more of that patch than it leaves; now the part with the most points that have nothing close above them does. At 167 of 250,596 read points (frame 6, commit 92f9660e) the camera still asked the sky itself.

## 5. Is it right?

- Without the option the images are those of the code before (b5ee2b24) to the last digits: largest difference 4e-7 (`results/coflo151/same.py`, the measured commit).
- New tests (`tests/test_coflo_sky_map.py`, 26): the two parts add up to the environment and are drawn with the density that is reported; the maps against 4,096 rays a place, outside and inside a shed (0.7 % and 0.6 % off in the median); the foot of a wall and the edge of a block; the parts of a patch against a flood fill; the kernels' smoothing against the same on tensors; the source state in the mean; a pose reached by two ways gives the same maps bit for bit; the image shape by shape (floor, box and the two metal sheets within 0.1 %, a coated ball 0.5 %, a lacquered pearl 0.9 %, a wall 1.6 % at a noise of 0.7 %); fewer reads than samples, a state from before an edit. Of the light that is kept: now = past the shapes that stand - taken, ray by ray and to the bit; with the same rays the state, its moments and the flux of the patches are those of a source that asks everything
  (2e-6), with materials and lobed patches too (below 1e-5); its maps are closer to 4,096 rays a place than those of one ray, also beside the moving block; patches that no moving shape is in the way of keep state and map to the bit from build to build; another shape that begins to move starts the gathering anew, an emitter that moves ends it; a strip of 5 mm x 2 m through a sheet is cut.
- All 52 test files of the package pass. On the measured commit 51 of them did (`results/coflo150b/merge/sky4/tests/summary.txt`); the other one, `tests/test_coflo_cuda_kernel.py`, looked for the wording of a generated program, which has got one more argument. It was adapted with the next commit, together with a test of what the
  argument does (`results/coflo151/t_cuda.log`); nothing in `coflo/` changed in between.

## 6. Limits

- One scene, one environment map, one GPU. Only where the kernels trace the scene: the rooms of the Playground go through Mitsuba and are as before.
- The maps are an approximation: light that changes within 7 cm on a patch of 0.8 is smoothed, faint light more. Close to the foot of a wall outdoors the test finds the map 11 % too bright.
- What is left of the noise at one sample are the edges of the sun's shadows and of objects.
- The ceramics on the table are 4 % too dark without noise, before as now and in both arms (`results/coflo151/ceramics.py`; the glazed bodies up to 15 %). Not a matter of this change; the cause was not looked for.
- The sun is told from the sky by a share of the sphere. An environment with a bright lamp wider than that has it in the sky.
- The parts of a patch are found by rays between its points, a tenth of a cell above the surface: what stands on the surface is seen, what hovers above it is not. Where two parts of one patch are both in view, one of them has the noise of single rays.
- The time: +2.7 ms in the source stage with the smallest patches flat, +0.2 as it is. A shape that moves for the first time starts the gathering anew: the source stage of that build takes 139 ms
  (227 as it is), and that of the 56 builds after it 16.1 (34.1). The first image after that has maps of eight rays a point.
- The patches of the moving shapes themselves are asked with one ray a point at every build, as all were before: their maps have that noise. Where an emitter moves nothing is kept.
- The light that is kept takes 191 MB of the device's memory, 1,629 as it is. As it is the process then holds 11.8 GB at most, 10.3 before, of the 12 that it is allowed to take: little is left. The responses take 3.1 ms longer there; why was not looked for.
- Open with the owner: whether the option becomes the default, and whether the one sample goes through the middle of its pixel; the number of this record.
