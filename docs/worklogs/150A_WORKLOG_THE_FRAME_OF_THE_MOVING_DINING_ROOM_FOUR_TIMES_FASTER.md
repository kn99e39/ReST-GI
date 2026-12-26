# WL150A — The frame of the moving Dining Room, four times faster

Append-only record. Follow-up of [WL150](150_WORKLOG_THE_DINING_ROOM_WHILE_ITS_PARTS_MOVE.md) (suffix): the same scene, the same measurement, the frame time. The number follows WL150's, which is provisional.

- Date: 2026-12-26, evening. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner, 2026-12-26 about 20:10, after the answer that the pipeline has no advantage in time in this scene: "최대한 더 최적화를 시켜보자".
- **What kind of progress this is:** runtime optimisation, and one step of relation reuse (section 4). Reported apart.
- Code: canonical (`coflo/`), commits `7b9994af` and `c7324c9a` on top of `5b6763e2`. The training, the generator with position octaves and the Dr.Jit camera are the ten uncommitted files of worklog 140A, used as a copy, unchanged; their adoption is open.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/150A/` (four figures, a GIF, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`). Raw data in `results/coflo150a/` (not tracked); numbers below are read from `numbers.json` or from the logs that the text names.

## 1. Result

The Dining Room of WL150 (53 meshes, 4,055 patches, about 10 million link entries), the objects somewhere else in every frame, the generator trained in WL150. Medians, every stage awaited.

| ms a frame: WL150 / now / now with the economy of section 5 | all five groups, 512 x 512, 1 spp | one group | all five, 1024 x 1024 | all five, 16 spp |
| --- | --- | --- | --- | --- |
| whole frame | 1,561 / **320** / **188** | 1,496 / 280 / 145 | 1,568 / 326 / 191 | 1,643 / 342 / 216 |
| state build | 1,220 / 270 / 141 | 1,168 / 227 / 99 | 1,221 / 270 / 140 | 1,210 / 270 / 141 |
| image | 319 / 42 / 38 | 318 / 44 / 39 | 343 / 47 / 42 | 425 / 65 / 67 |
| Mitsuba's path tracer, same samples | 19 | 20 | 23 | 38 |

The images are those of WL150 (section 6). Against the path tracer with 16 samples a pixel, whose median pixel is no better than ours with one, the frame is still 9 times slower as it is and 6 times with the economy. **The pipeline is not competitive with path tracing in this scene.**

## 2. A correction of WL150

Worklog 150 (sections 1 and 7 of its text) and `evaluation/150/index.html` say that the caustic chains (854 ms) and the camera pass (317 ms) spend their time on Dr.Jit, which records their kernels in Python at every launch. **That was wrong, and it was mine.** I had measured that the kernels run a few milliseconds and are not compiled anew, and took the rest for recording without taking the two passes apart. Taken apart (`experiments/coflo150a/passes_profile.py`, `results/coflo150a/dev/passes_profile.log`):

| ms a frame | chains | camera pass |
| --- | --- | --- |
| the recorded kernel, with its recording | 18 | 18 |
| `SurfaceCarrier.address` of the hits on meshes (torch, one chart after the other) | 289 | 289 |
| the start points on the chain patches: the charts' points and densities (torch) | 546 | |
| a second recorded kernel for the chains' light at read points on meshes | | 8 |

A set of hits cost 0.3 s whatever their number: some dozens of tensor operations and a dozen waits for the device, for each of the 52 mesh surfaces. The owner was told the wrong cause on 2026-12-26; the correction went to the owner the same evening. The page of WL150 is left as it is.

## 3. What was changed

1. **The address of hits on meshes in a kernel** (`coflo/geometry/mesh_address.py`, `.cu`). The charts of all mesh surfaces lie in one set of tables; a kernel finds patch, place and direction bin of every hit that names its triangle, in double precision, along the path of `AtlasChart.locate`: the split triangle, its patch, the tables of the sections, and the sweep over the pieces of the patch where the tables do not answer. `SurfaceCarrier.address` uses it by itself; `address_by_charts` is the former way and stays the reference. On 505,000 hits of the room, at three placements: no other patch, no other bin, u and v within 1.1e-8; 8 ms against 455 to 465 (`results/coflo150a/dev/address_check.log`). The kernel answers every hit on a mesh there; the eighth of the hits that lie on the one analytic rectangle of the scene go the former way.
2. **Start points of the chains from the triangles** (`delta_chains.py`, `.cu`). A start point was the chart's point at two numbers, with the chart's density as a weight. It is now even in area on the triangles that the patch consists of: one number picks the triangle by its share of the area, the rest of it and the other number the place in it. No chart map is asked. A trace of 4.2 million start points with its pilot takes 30 ms in place of 915. With one fixed allocation of the start points and six seeds each the flux of all arrivals is 1.381 +- 0.004 (triangles) against 1.361 +- 0.008 (charts), 1.5 % more, two standard errors; per receiving patch the two differ by 13 % of the means of six seeds, and two seeds of one way by 15 to 24 % (`chains_stats.log`, `chains_check_2.log`). Not followed up: whether the charts' way lost a little light.
3. **The chains' light lands on the lobed patches a few at a time**, on those that records arrive on. It was one buffer of 1.8 MB for every lobed patch, 2.3 GB here.
4. **Covered parts** (`exposure.py`): the grid points of mesh patches, which stand in the rest frames, are kept between updates: 43 -> 6 ms.
5. **Which links are tested again after an edit** (`links_kernels.cu`, `find` and `confirm`). A link was tested again for a mesh of another body when no plane of the mesh's box separates the box from both of its elements. Now: when one of its own segments, the ones whose rays decide its entries, meets the box before or after the edit. That is exact for a link that was not split for its visibility; split ones are tested as before. Doing this inside `find` made it five times slower (61 ms): the few lanes that look at their segments held up the lanes beside them. So `find` lists these links and a second kernel decides them: 17 + 6 ms, and the rays of an update fall from 68 to 35 ms.

Where the time of a frame goes (all five groups, 512 x 512, 1 spp):

| ms | WL150 | now | with the economy |
| --- | --- | --- | --- |
| caustic chains | 854 | 34 | 29 |
| camera pass | 317 | 40 | 36 |
| links | 125 | 62 | 61 |
| coupling | 79 | 79 | 26 |
| responses (WL150: with the landing of the chains' light) | 65 | 16 | 5 |
| Global generator | 46 | 28 | 5 |
| source light | 37 | 38 | 10 |
| moving the meshes, generator's inputs, assembly, state read | 31 | 18 | 13 |
| largest device memory of torch (GB) | 12.3 | 12.4 | 5.6 |

(The generator's stage varied between 28 and 48 ms in the runs of WL150 and of this batch without a change of its code; torch's cache is given back inside it.)

## 4. Global Factor Selective Reuse (apart from the speed)

| all five groups move | WL150 | now |
| --- | --- | --- |
| link entries kept | 74 % | 84 % |
| links between elements: made anew / tested again / kept | 12 / 27 / 62 % | 12 / 7 / 81 % |
| patches whose factors c, a are made anew | 245 of 4,055 | 245 of 4,055 |
| generator's stage with kept factors / with all made anew (ms) | 45.6 / 48.9 | 28.1 / 35.5 (with the economy 4.6 / 14.2) |

- Relation reuse grew: a fifth of the links that were tested again in WL150 are tested again now, and the entries are still those of a build from nothing (the tests of `tests/test_coflo_links.py`). With one group moving 96 % of the entries are kept.
- Factor reuse is what it was. Its saving is 7 ms of 320, or 10 ms of 188 with the economy, where it is two thirds of the generator's stage.
- What limits it is unchanged: the source state is asked again at every point, both couplings run over all entries, the responses over all patches, and the generator's state is made for all patches from a latent that joins them all. No radiance value is carried from one frame to the next. That is the next question, not answered here.

## 5. An economy that waits for the owner's decision

`SplitResponse(small=)`, `FirstHitRenderer(small=)`: the smallest patches that together hold a stated share of the area of all patches answer like diffuse patches of their response's mean albedo, and hold the flux alone. The light they pass on keeps its amount and loses its direction. A surface whose patches all do gets links no finer than a diffuse one's. The camera and the caustic chains treat these surfaces as before, by their real response. The rule looks at areas, not at materials.

With a share of 4 % in this room: 1,822 more patches are flat (3,575 of 4,055): chair legs, feet, handles, parts of the chairs' shells. They had held up to 3,136 numbers a node, 6.8 GB of the device. The frame takes 188 ms in place of 320. Against path tracing the images are the same within what two draws of the chains differ by: blocks 6.76 % (6.81 without), the state's part 26.5 % (26.9); the two sets of images differ by 0.41 % (blocks, median of 48 frames).

It is a lossy economy. `docs/Architecture.md` rules such things out ("Do not introduce lossy bottlenecks or shape-specific shortcuts for compatibility or economy"), so it is off by default, the living document names it as unresolved, and whether it may be used is the owner's to decide. With 2 % of the area the frame takes 206 ms (`results/coflo150a/profile/small_0.02_all_512_1.json`).

## 6. Is it the same light?

| 48 frames of the motion, 64 samples, against path tracing with 1,024 (medians, %) | WL150 | now | with the economy |
| --- | --- | --- | --- |
| whole image: relative L2 of 8 x 8 blocks | 6.84 | 6.81 | 6.76 |
| whole image: light | -0.21 | -0.20 | -0.22 |
| the part read from the state: blocks | 26.91 | 26.92 | 26.49 |
| against WL150's images of the same frames: blocks | | 0.17 | 0.47 |

Error of one image against 8,192 path-traced samples, mean of three frames: the median pixel 4.5 % of the image mean with one sample (path tracer: 17.1 % with one, 7.2 % with 16, 4.0 % with 64); relative L2 of 8 x 8 blocks 7.1 % with 64 samples (path tracer 3.8 %). As in WL150.

The rooms of the Playground, the code before (`5b6763e2`) / now, one run each of twelve edits: build after an edit near 41.3 / 42.4, sss 22.7 / 23.9, area 21.6 / 22.4, glass 22.4 / 22.1, cushion 10.8 / 11.4 ms; the read states differ by less than 0.0001 %, the draft images are the same. The second kernel of an update costs these small rooms about a millisecond.

All 47 test files pass (`results/coflo150a/tests_final/summary.txt`), among them the new `tests/test_coflo_mesh_address.py` and two new tests of `tests/test_coflo_split_states.py`.

## 7. How the work ran

- A workflow of several agents was prepared for this batch (`results/coflo150a/BRIEF.md`: an own ray tracer, the states, the links, in parallel). Its launch was refused by the permission mode of the session. The work was done by one session in sequence, and the first profile of it (section 2) showed that the own ray tracer was not what the frame needed.
- Every GPU program of the batch ran through `results/coflo150a/gpu.sh` (one at a time) with torch capped at three quarters of the card. No incident.

## 8. Limits and what is left

- One scene, one GPU, one run a setting. The comparison with the path tracer is at equal samples a pixel and by the median pixel; by the relative L2 of the pixels one sample of ours is worse than one of the path tracer.
- What the frame of 320 ms consists of now: the two couplings (79), the update of the links (62, of it 35 rays), the three recorded kernels of Dr.Jit with what surrounds them (chains 34, camera 40, source 38), the generator (28), the responses (16). No single cause is left that is as large as the one of section 2.
- Not done: a ray tracer of our own for the camera, the chains and the source (about 50 ms of recorded kernels); an update of the source state and of the first coupling for the patches whose light an edit changes (section 4); fewer visibility rays for small or distant links.
