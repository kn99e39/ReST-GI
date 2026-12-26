# WL150 — The Dining Room while its parts move

Append-only record. The number 150 is provisional: it is the owner's to confirm.

- Date: 2026-12-26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's order of 2026-12-26, about 14:45: "그리고 그거 끝나면 Dining Room 학습 및 렌더링 시도해서 frametime을 보고 싶어. 정적 scene 말고 동적 profile."
- Code: canonical (`coflo/`), commit `11802e31` on top of `1e345d4e`. The training, the generator with position octaves and the camera pass come from ten files of worklog 140A, which are uncommitted development code of another session; they were used as a copy, unchanged (`results/coflo150/overlay_sha256.txt`). Their adoption is open.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/150/` (five figures, a GIF, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`). Raw data in `results/coflo150/` (not tracked).

## 1. Result

Dining Room of the Dynamic Neural Radiosity release (geometry by Wig42, CC BY 3.0): 53 meshes, 269,538 triangles, 15 materials, an environment map behind blinds. Five groups move: two ceramic groups on the table, the painting, two lamps. 4,055 patches, 10.1 million link entries. Every frame the objects stand somewhere else.

| ms a frame, median | all five groups, 512 x 512, 1 spp | one group, 512 x 512, 1 spp | all five, 1024 x 1024, 1 spp | all five, 512 x 512, 16 spp |
| --- | --- | --- | --- | --- |
| whole frame | 1,561 | 1,496 | 1,568 | 1,643 |
| state build | 1,220 | 1,168 | 1,221 | 1,210 |
| image | 319 | 318 | 343 | 425 |
| path tracer of Mitsuba, same samples, same frames | 18 | 18 | 22 | 36 |

**The pipeline has no advantage in time over path tracing in this scene at present: one sample takes 86 times as long.** In the time of one of its frames the path tracer takes several hundred samples a pixel (1,024 samples took 1.6 to 1.8 s).

Of the 1,561 ms

| | ms |
| --- | --- |
| caustic chains (Dr.Jit) | 854 |
| camera pass (Dr.Jit) | 317 |
| links | 125 |
| coupling | 79 |
| responses | 65 |
| Global generator | 46 |
| source light | 37 |
| moving the meshes, generator's inputs, assembly, state read | 31 |

The two passes that run through Dr.Jit take 1,171 ms. Their kernels run for a few milliseconds and are not compiled anew; the time is that of recording them in Python at every launch, which grows with the number of shapes and materials (`results/coflo150/dev/basics.log`, `compiles.log`). Without them 390 ms are left.

## 2. Is it the right light?

- Against path tracing with 1,024 samples over 48 frames of the motion (64 samples of ours): light -0.2 %, relative L2 of 8 x 8 blocks 6.8 % (median). Of the light read from the state alone: -2.6 %, 26.9 %.
- Error of a single frame against 8,192 samples, mean of three frames: the median pixel is off by 4.5 % of the image mean with one sample of ours, by 17.1 % with one of the path tracer, 7.2 % with 16, 4.0 % with 64. In the relative L2, which the noise of the direct light decides, one sample of ours is worse than one of the path tracer (161 against 124 %), and from 16 samples on ours no longer falls as fast (blocks: 7.1 % at 64 samples, path tracer 3.8 %).
- With the taught state in the generator's place (explicit composition of all orders) the start pose came to 0.9987 of the light, blocks 6.9 %. So what is left is mostly not the generator's.

## 3. Training

6,000 steps in 24 minutes, 1,500 random placements of the five groups, four steps each. A record is the explicit composition of the same responses and the same coupling that the runtime uses (`experiments/coflo150/teach.py`), 0.7 s; no packets are traced. Settings: those of worklog 140A for still mesh scenes (`results/coflo150/train_1/settings.json`).

On eight placements that were never trained on, relative L2 at the end: 2.7 % of the flux per patch, 6.1 % per direction bin, 8.3 % per place on the patch. The light of another placement in its place: 7.1 % per patch. The motion changes little of the light of this room as a whole, so the gain of the generator over a state that stands still is a factor of 2.6 here, not more.

## 4. Global Factor Selective Reuse (apart from the speed)

| | all five groups move | one group moves |
| --- | --- | --- |
| patches whose costly factors c, a are made anew | 245 of 4,055 | 15 of 4,055 |
| link entries kept | 74 % | 87 % |
| links between elements: anew / tested again / kept | 12 / 27 / 62 % | 2 / 24 / 74 % |

- After an edit 94 % of the patches (one group: 99.6 %) keep the learned factors c and a, within the tolerance of WL149 (0.1). This is approximate reuse. The images differ from those with all factors made anew by 0.02 % (blocks, median of 48 frames, largest 0.04 %).
- **It saves 3.3 ms of a frame** (48.9 against 45.6 ms of the generator's stage). Most of that stage is not the factors: it is there with 15 renewed patches as with 245. The tokens, the matrices Q and P and the state made from the factors are computed for all patches in every frame.
- Relation reuse: the kept links are exact, but for single grazing rays (section 5).

## 5. What had to change in the canonical code

1. **Moving meshes.** `MeshSceneAdapter.place` moves the meshes of a loaded scene in place. `FirstHitRenderer` takes a GlobalGenerator with kept factors.
2. **One ray a segment.** The links asked every mesh on a segment's way for itself. All meshes are now one structure for the ray tracing units, made anew when one has moved: update of the links 1,780 -> 125 ms with all five groups moving.
3. **Links of uneven mesh patches.** The composed state grew without bound. Three causes, found by comparing form factors with rays:
   - the visibility test left out as much of a segment at a mesh as the element is large, so light passed through thin things and walls. Segments now start and end on the surface;
   - many patches of the atlas partition are rings or go around an edge (1,527 of 4,055 with more than twice the area of the flat cell of their corners), and the flat cell stood for them. The segments now measure these links themselves; mesh patches that are parallelograms (73 % of the meshes' area) are treated as patches of planes;
   - a small patch close to the middle of a large one sent it many times its light. A patch much smaller than a coarse receiver now asks from its own side.

   What a patch sends arrives at most 2.1 times (49.6 before; 1 is the limit in truth; median 0.93). The links as a whole bring 0.907 of the light where rays find 0.949; most of what is missing is what bent objects see of themselves.
4. **Reading a state from its numbers.** The camera reads the numbers that the state holds without forming direction nodes, which keeps the state of this room within the card. This path had an error during development, found and mended before the commit: for a narrow lobe over a diffuse base the reader looked for the base behind the end of the state, so ceramics were dark. A test holds it now.

Rooms of the Playground, before / now (one run each): builds near 39.7 / 41.5, sss 20.8 / 22.6, area 20.9 / 21.3, glass 20.4 / 21.1, cushion 12.4 / 10.5 ms. States and images of the first four are the same (under 0.0001 %). **`cushion`, the only one with uneven mesh patches, is a little worse against path tracing: 1.41 % rms in place of 1.24.**

All 46 test files pass (`results/coflo150/tests_1/summary.txt`). One test was loosened: two builds of links within a moved mesh may differ in single rays that graze it (fewer than one entry in a thousand, 2e-5 of the light), since segments now touch the surface.

## 6. The GPU stopped answering once

At 15:52:12 the display driver reported that the GPU did not answer (TDR), 42 s after the start of a diagnostic run of this batch, and the owner had to restart the PC. The run is the likely cause; which kernel it was is not known. It reserved up to 16.8 GB on a card of 16, and it contained the read beyond the end of a buffer of section 5.4. Since then device memory is capped, ray launches hold a quarter of the pairs (longest launch 52 ms), and nothing of the kind has happened.

## 7. Limits

- One scene, one GPU, one run a setting. The path tracer's time includes its own recording, as ours does.
- Patches of 0.8 units (of a room 11 x 9 x 14), links with 16 segments and no further splitting for visibility.
- The motion covers what the release's animation covers; the light does not move.
- The errors of the state's part (26.9 % of blocks) lie at contacts, at the ceramics and along the edges of the walls. They were not taken apart further.

## Addendum, 2026-12-26 evening (WL150A): the time of the chains and of the camera pass was not Dr.Jit's recording

Section 1 says that the two passes that run through Dr.Jit take 1,171 ms and that "the time is that of recording them in Python at every launch". That is wrong. Taken apart in WL150A (`experiments/coflo150a/passes_profile.py`, `results/coflo150a/dev/passes_profile.log`): the recorded kernels take about 18 ms each; 578 ms are the carrier's address of hits on meshes (`SurfaceCarrier.address`, torch, one chart after the other, 0.3 s a call whatever the number of hits), 546 ms the charts' points and densities for the start points of the chains. `basics.log` and `compiles.log` show that the kernels run a few milliseconds and are not compiled anew; the conclusion that the rest was recording was drawn without measuring it. Section 7 ("the path tracer's time includes its own recording, as ours does") stands for the 18 ms. The frame times, the images and the counts of this record are not affected. `evaluation/150/index.html` carries the same sentence and is left as it is; `evaluation/150A` states the correction. See [WL150A](150A_WORKLOG_THE_FRAME_OF_THE_MOVING_DINING_ROOM_FOUR_TIMES_FASTER.md).
