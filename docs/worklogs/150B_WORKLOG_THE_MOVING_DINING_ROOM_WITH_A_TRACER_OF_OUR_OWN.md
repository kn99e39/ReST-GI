# WL150B — The moving Dining Room with a tracer of our own

Append-only record. Follow-up of [WL150A](150A_WORKLOG_THE_FRAME_OF_THE_MOVING_DINING_ROOM_FOUR_TIMES_FASTER.md) (suffix): the same scene, the same measurement, the frame time. The number follows WL150's, which is provisional.

- Date: 2026-12-26 21:45 to 2026-12-27 evening. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner, 2026-12-26: "최대한 더 최적화를 시켜보자"; about 21:45 "이제 봤네. workflow의 실행을 허용할게."; about 22:20 "좋아. Agent들의 후보가 네가 봤을 때 타당하면 순차적으로 검증 및 반영을 진행하도록 해"; 2026-12-27 about 15:40 "일단 혹시 모르니 별도 worktree에 체크아웃해서 통합하면 좋을 것 같네."
- **What kind of progress this is:** runtime optimisation, and a step of relation reuse (section 4). The reuse of the learned Global factors is what it was. Reported apart.
- Code: canonical (`coflo/`), from `0739171a` to `b7eaf657` (merges: coupling `c5032bea`, links `d45d506c`, tracer `b7eaf657`). The training, the generator with position octaves and the Dr.Jit camera are the ten uncommitted files of worklog 140A, used as a copy, unchanged; their adoption is open.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/150B/` (five figures, a GIF, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`). Raw data in `results/coflo150b/` (not tracked).

## 1. Result

The Dining Room of WL150 (53 meshes, 4,055 patches, about 10 million link entries), the objects somewhere else in every frame, the generator trained in WL150. Medians, every stage awaited. "Flat" is the economy of WL150A (`small=0.04`: the smallest patches, 4 % of the area, hold the flux alone), off by default, the owner's decision still open.

| ms a frame, WL150A / now | all five groups, 512 x 512, 1 spp | one group | all five, 1024 x 1024 | all five, 16 spp |
| --- | --- | --- | --- | --- |
| as it is | 320 / **131** | 280 / **119** | 326 / **135** | 342 / **150** |
| smallest patches flat | 188 / **64** | 145 / **54** | 191 / **69** | 216 / **91** |
| Mitsuba's path tracer, rendering alone, same samples (now) | 16 | 17 | 20 | 35 |

(WL150 took 1,561 ms for the first column.) Section 7 compares with the path tracer in the same time. The learned generator was not trained again and nothing of it was replaced.

| ms, all five groups, 512 x 512, 1 spp | as it is: WL150A | now | flat: WL150A | now |
| --- | --- | --- | --- | --- |
| moving the meshes | 8.2 | 1.2 | 7.5 | 1.2 |
| link update | 62.4 | 17.9 | 61.3 | 17.5 |
| generator's inputs (geometry) | 3.3 | 3.1 | 3.0 | 2.9 |
| source light | 37.5 | 21.8 | 9.7 | 7.1 |
| Global generator | 28.1 | 8.1 | 4.6 | 3.3 |
| responses | 15.8 | 12.0 | 4.9 | 3.6 |
| coupling | 78.9 | 50.9 | 26.2 | 17.3 |
| caustic chains | 33.6 | 6.7 | 28.8 | 6.6 |
| assembly | 4.5 | 4.6 | 0.7 | 0.7 |
| camera pass | 39.9 | 2.0 | 36.3 | 2.0 |
| state read | 2.1 | 2.0 | 2.0 | 1.8 |
| largest device memory of torch (GB) | 12.4 | 10.3 | 5.6 | 5.7 |

The frame after each merge, in their order (each measured once on the merged code): as it is 320 -> 251 (coupling) -> 198 (links) -> 131 (tracer); flat 188 -> 178 -> 130 -> 64.

## 2. What was changed

1. **Coupling, responses, generator** (`coupling_kernel.*`, `lobes.*`, `split_states.py`, `kept_factors.py`). The matrices of the covered parts are written only on patches whose covered part changed. Lobed receivers whose operators are waves in azimuth take the coupling's light by one product over the sectors. Entries that read the numbers of a lobed sender are listed sender after sender and done by lanes of their own. The numbers of mirrors are read in the state where they lie (the copy was 1 GB). Light of the sources and of the caustic chains lands on 3 to 4 % of the direction nodes of a lobed patch; the product that brings it to the numbers goes over the nodes that hold any, and over all where more than 30 % do. The generator's state is written in place. Which factors hold is asked of the device before the source is sent. The read state at a million points equals that of the code before to 1.8e-7 (relative rms; two runs of the unchanged code differ by 1.4e-7), the images to 0.000 %.
2. **Link update** (`links_kernels.*`, `exposure.py`). `find` ends the tests of most of the 19 million links by one test of a box around the link against the boxes of what moved (1.5 ms). A link between surfaces that stand remembers which of its segments were stopped; the moved meshes alone are asked with those segments, as they stood and as they stand, and the link is evaluated again only if an answer changed. The rounds with rays have lanes only for the pairs that ask for rays. Two settings that save rays or links at the price of exactness (`probe`) or without a gain in time (`within`) are off by default; `probe` saved 2 ms at most, with a large error in the entries.
3. **A tracer of our own** (`coflo/physical/scene_kernel.*`, `coflo/rendering/kernel_camera.*`, `coflo/geometry/mesh_address.cuh`, `delta_chains.*`, `direct_source.*`, `first_hit.py`). The camera pass, the caustic chains and the source light were three kernels that Dr.Jit 0.4.6 records in Python at every launch, on Mitsuba's scene, which had to follow every edit. They now run on one scene for the package's own CUDA / OptiX kernels: closest hit, surface, diffuse / rough plastic / rough conductor, area lights and an environment, and the carrier's address of a hit in the kernel that traces it. `FirstHitRenderer(tracer="auto")` takes it where the kernels know the whole scene, measured against Mitsuba's plugins before use (materials within 4.3e-6 here), and goes the former way otherwise (the Playground's rooms). No Dr.Jit kernel runs in a frame (63 did as it is, 54 flat), and an edit can leave Mitsuba's scene behind (`MeshSceneAdapter.place(mitsuba=False)`, 7 ms), which then raises an error when it is asked. The source light by itself gained nothing; it is on the kernels because only then can that scene stay behind.
   - 13 of 250,651 camera hits were looked up in all pieces of their patch, because the pieces overlap in the chart there, and held their launch for 9 ms. They now go through the pieces on the hit's line: camera pass 11.3 -> 2.0 ms, address of the chains' arrivals 6.1 -> 1.4 ms.

## 3. What the reviews found

Every stream was built by one agent and attacked by others before it was merged; I read every diff. Defects that were real, all mended, each with a test that fails on the code before unless named:

- Coupling: a state that is dark on every lobed patch raised an error, so the Playground's `area` room could not be built. The product over lit nodes was three to four times slower than the dense one where all nodes are lit: the choice between them is new.
- Links: what a relation is made with depended on the poses at which it was made, so an object that returned to a pose did not get back bit-equal entries; a link kept while its body moved went on with old numbers after the body had come to rest and something else came near. After the mends seven series of about 150 random edits give no difference from a build from nothing.
- Tracer (three reviewers, twelve defects): with many samples from one call the direct light of a pixel settled at a wrong value, because the place in the pixel, the point on the light and the scattered direction came from one sequence in the same order; meshes that a carrier holds in their object frame stood in the wrong place; a bitmap on an area light with another filter or wrap mode shone wrongly; edited materials and replaced sensors were not seen; a cube that the carrier holds as a box stopped the renderer; one launch over a mesh of 320,000 triangles, whose charts have no tables, was not bounded (now 8.7 ms at most there). None of these touched the images or times of the Dining Room above.

## 4. Global Factor Selective Reuse (apart from the speed)

| all five groups move | as it is: WL150A | now |
| --- | --- | --- |
| link entries kept | 84.3 % | 89.9 % |
| links between elements: made anew / tested again / kept | 11.9 / 7.1 / 81.1 % | 11.9 / 1.8 / 86.4 % |
| patches whose factors c, a are made anew | 245 of 4,055 | 245 of 4,055 |
| generator's stage with kept factors / with all made anew (ms) | 28.1 / 35.5 | 8.1 / 18.4 (flat 3.3 / 12.9) |

With one group moving 98.2 % of the entries are kept (95.8) and 0.3 % of the links are tested again (3.5); 15 patches get new factors.

- **Relation reuse grew**; it is exact but for links within a body that moves, which keep the numbers of an earlier pose (at most 2,180 of 19 million at the frames looked at, only within two lamps, the rule of the code before).
- **Factor reuse did not change.** Its saving is 10 ms a frame in both arms (all factors made anew: 141.4 and 74.7 ms): 8 % of the frame as it is, 16 % with the flat patches.
- What stays valid after an edit was measured by an agent on the code of WL150A (`results/coflo150b/scout/SELECTIVE.md`; next frame, all five groups moving, as it is). Changed by more than a millionth of their level: the source state on 282 of 1,842 patches, the generator's state E on all 4,055. Changed by more than 1 %: E on 312. Every patch receives the same latent of the scene, so none of E stays exactly; within 1 % it stays on 92 % of the patches.
- The kept factors depend on where the objects have been: frame 6 again after frame 7 gives an E that differs by 0.92 %, while the relation returns to the same entries.
- A complete selective composition was designed and its approximations simulated (image off by 0.012 %, no growth over 15 frames). Its predicted gain on the code of WL150A was 20 ms of 188 (flat); as it is the kept states (7.9 GB) do not fit on the card. No such code exists. The limit is that one moving object changes a few link entries on 70 to 85 % of the patches.

## 5. What the cost goes with, and a rule that was built and not merged

The same agent mapped the cost (`results/coflo150b/scout/COSTMAP.md`): it goes with the number of patches, not with area, light or pixels. 1,046 of the 4,055 patches are far sides of two-sided meshes that almost no light reaches: 0.15 % of the flux sent, 22 % of the entries, 44 % of the numbers of the states. Without them, by a crude switch, the frame of WL150A's code took 205 in place of 327 ms.

Two rules were built from that (branch `wl150b_backs`, `704ab4e5`; its review was cut off by a usage limit and not repeated; **not merged**):
- by connected body, exact: 124 patches go (the estimate had been 222), no gain in the frame;
- by the share of directions from a side that leave the mesh (at least 0.02), approximate: 638 patches go in all, frame 324-327 -> 248 ms as it is and 195-202 -> 163 flat on the code of WL150A. They sent 0.035 % of the flux. With the generator as trained the state loses 0.75 % of its light; whether training on the smaller carrier mends that is not known. The kernels of section 2.3 do not know the rule.

Coarser settings were measured too and are not proposed: patch size 1.2 in place of 0.8 gives 153 in place of 207 ms (flat) with the error of the taught image 7.85 in place of 7.15 %.

## 6. Is it the same light?

| 48 frames of the motion, 64 samples, against path tracing with 1,024 (medians, %) | as it is: WL150A | now | flat: WL150A | now |
| --- | --- | --- | --- | --- |
| whole image: relative L2 of 8 x 8 blocks | 6.81 | 6.69 | 6.76 | 6.63 |
| whole image: light | -0.20 | -0.15 | -0.22 | -0.18 |
| the part read from the state: blocks | 26.92 | 26.92 | 26.49 | 26.57 |
| the part read from the state: light | -2.56 | -2.42 | -2.68 | -2.54 |

The images are not those of WL150A sample by sample: the tracer draws other numbers. They differ by 2.80 % (blocks), and two sets of camera samples of one tracer by 2.6 (kernels) and 2.9 % (Mitsuba). Coupling and links alone changed the images by 0.000 %.

The rooms of the Playground, the code of WL150A (`0739171a`) / now, one run each of twelve edits: build after an edit near 42.8 / 37.6, sss 23.0 / 21.4, area 23.3 / 22.0, glass 22.4 / 22.1, cushion 11.1 / 11.6 ms; the read states differ by at most 0.0001 %, the draft images by at most 0.0001 % (rms). The Playground's scenes have adapters of their own and go through Mitsuba as before.

All 51 test files pass (`results/coflo150b/merge/v4_final/tests/summary.txt`), four of them new: `test_coflo_scene_kernel`, `test_coflo_kernel_camera`, `test_coflo_light_kernels`, `test_coflo_first_hit_tracer`.

## 7. Against the path tracer in the same time

Frame time and error of one image at 512 x 512, the edit of the scene included on both sides (7 ms of the path tracer's), against 8,192 path-traced samples, mean of three frames (`experiments/coflo150b/equal_time.py`):

| | ms a frame | median pixel (% of the image mean) | relative L2 of the pixels (%) | relative L2 of 8 x 8 blocks (%) |
| --- | --- | --- | --- | --- |
| ours, flat, 1 sample | 67 | 4.48 | 162.7 | 34.27 |
| ours, flat, 4 samples | 69 | 3.93 | 63.4 | 11.63 |
| path tracer, 32 samples | 65 | 5.39 | 26.0 | 5.30 |
| ours, flat, 16 samples | 91 | 3.80 | 33.6 | 7.60 |
| path tracer, 48 samples | 84 | 4.52 | 22.9 | 4.28 |
| ours, as it is, 4 samples | 133 | 3.91 | 63.5 | 11.69 |
| ours, as it is, 16 samples | 150 | 3.78 | 33.7 | 7.67 |
| path tracer, 16 samples | 42 | 7.24 | 36.5 | 6.89 |
| path tracer, 64 samples | 106 | 3.96 | 20.1 | 3.78 |

In about the same time (65 to 69 ms) the median pixel of ours with flat patches is nearer to the reference than the path tracer's (3.9 against 5.4 %), and by the two L2 measures the path tracer is nearer (blocks 5.3 against 11.6 %). At 84 to 91 ms it is the same picture: 3.8 against 4.5 % and 7.6 against 4.3 %. As it is, a frame (133 to 150 ms) takes longer than 64 samples of the path tracer (106), whose median pixel is about as near (3.96 against 3.78 to 3.91 %) and whose L2 measures are half of ours. What part of our L2 error comes from the camera pass and what from the state was not taken apart. **So the pipeline is ahead of path tracing in this scene by one measure of three and only with the economy; WL150A's statement that it is not competitive holds for the frame as it is.**

## 8. How the work ran

- Workflows of agents, allowed by the owner: links, coupling, a scout, the tracer (core, then camera and light, integration, three reviewers), back sides. A usage limit stopped all of them three times (12-26 23:33, 12-27 04:58 and 08:57, the last one a weekly limit of the model; the session went on with another model from 13:43). They were continued in their checkouts.
- Coupling and links were verified on exported copies and merged into `Canonical_CoFLO` in the main checkout. From the owner's word on (15:40) the integration ran in a worktree of its own (`C:/Projects/ReST-GI_wt150b`, branch `wl150b_integration`), and `Canonical_CoFLO` was moved to it after everything above had passed there.
- Every GPU program ran through the lock of WL150A, one at a time, torch capped at three quarters of the card. Another session's picture runs shared the lock on 12-27 from 13:48:57 to 14:48:45. No incident.
- A slip: the first run of section 7 had a row "96 samples" of the path tracer whose error was that of 64; the run was repeated without it (`results/coflo150b/final/superseded/`).

## 9. Limits and what is left

- One scene, one GPU, one run a setting. The frame times "WL150A" are those of that batch, not measured again in the same hour; the agents' baselines of the same day were 317 to 336 ms as it is and 186 to 195 flat.
- The tracer's gate covers what the kernels know: no smooth plastic, smooth conductor or dielectric, no medium, no analytic spheres or boxes. Such scenes run as before.
- The gate for environments compares the mean difference, not the largest one (single directions at the edge of a sun are up to 1.9e-3 off); that criterion was set by the agent after it had seen the number.
- Where the floor and a wall are coplanar the two tracers name different surfaces on some 170 to 290 pixels.
- `compose._trim` empties torch's cache where less than 3 GB of the device are free. As it is that cost 20 to 40 ms a frame whenever it fired; it did not fire in the final runs (10.3 GB). Not changed.
- Of the 131 ms as it is the coupling is 51, the source 22, the link update 18, the responses 12; of the 64 ms flat the link update and the coupling are 17 each.
- Open with the owner: the economy with flat patches (WL150A, section 5); the back sides (section 5).
