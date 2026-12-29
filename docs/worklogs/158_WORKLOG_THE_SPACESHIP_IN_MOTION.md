# WL158 — The Spaceship in motion, beside NRC and path tracing

Append-only record. A new number, since a scene with a glass canopy in motion meets the first-hit renderer for the first time; the number is provisional, the owner classifies.

- Date: 2026-12-29, 20:40 to 23:58. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29: "그럼 Spaceship이나 SSS에서도 최적화를 좀 진행해줬으면 좋겠는데. 그 전에, 일단 NRC로 기준점부터 설정해보자."; and "좋아. 시작해." to: the bar is the better of NRC and path tracing with the OptiX denoiser at 20 ms, the Spaceship first, then Lego.
- **What kind of progress this is:** Runtime Optimization, and defects of the image. Global Factor Selective Reuse: not measured, there is no generator for this scene (section 6).
- Code: canonical (`coflo/`), branch `wl158_glass_in_the_kernels`, measured commit `8f88aba4`, from `670e6621`. **Not merged.**
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/158/`. Scripts: `experiments/coflo158/`; raw data in `results/spaceship/` (not tracked). The reference point: `C:/Projects/NRC_Scenes` (its README_SCENES.md).

## 1. Result: the bar is not met

The Spaceship (Bitterli), 640 x 360, with its canopy of rough glass. The whole ship rises and turns; medians over 48 frames from the edit to the idle device; images of frames 0, 16 and 32 against 32,768 path-traced samples, sRGB, white at 1, the scene's tent filter.

| | ms a frame | PSNR, dB | as it is, dB |
| --- | --- | --- | --- |
| path tracing, 64 samples, OptiX denoiser | 20.7 | 40.77 | 32.44 |
| NRC, 64 samples, OptiX denoiser | 18.5 | 38.82 | 30.09 |
| ours, 4 samples, Reconstructor | 22.7 | 37.29 | 26.43 |
| ours, 8 samples, Reconstructor | 25.4 | 39.00 | 29.08 |
| ours, 16 samples, Reconstructor | 31.7 | 40.29 | 31.36 |
| ours, 16 samples, Reconstructor, the partition as it was | 35.0 | 40.35 | 31.37 |

The 1.8 ms of the OptiX denoiser are counted, the making of its guides is not (they were clean ones from Mitsuba). Our Reconstructor was trained on this scene, the OptiX denoiser was not. Our own time without a Reconstructor went from 108 ms a frame at four samples to 21.3.

Where the light is: 98 % of the image is light that the camera owns (order n = 1), the states hold 0.85 % of it. A sample of ours is worth about three of the path tracer (31.4 dB at 16 samples, 26.7 there), but what a frame costs before its first sample, about 20 ms, is more than the path tracer's whole frame.

## 2. The partition

Ours has 256 patches a surface at most (`surface_budget`, by the area of the surface) in place of the 4,096 of worklog 140: 4,551 patches and not 16,377. Only the two sheets of the backdrop, 80 m wide, differ (870 patches and 12,696); the 3,681 of the ship are the same. Without noise the images have 42.91 and 43.01 dB. It is a setting of the experiment, not a default. Pictures of both: figures 5 and 6 of the package.

## 3. What was done

| | effect, where it was measured by itself |
| --- | --- |
| Rough glass in the kernels: the material as Mitsuba's `roughdielectric`, the camera and the chains go through it | the canonical renderer draws the scene without Mitsuba |
| Where a path meets glass first the camera follows both ways | noise of 4 samples 1.70 -> 1.42 of the image mean |
| Among several emitters one is chosen by what each can bring to the point | noise unchanged (1.68 and 1.70: it lay in the canopy) |
| Shapes that start to move together are one body and one structure for the rays; the relation within a body is kept (`KernelScene.kinds`, `cluster_relation`) | with the next two 108 -> 68 ms, 13 of them for passes over the light that stands which end after 64 builds |
| The points of a build dealt out by the areas of the patches; every split state takes its rays one by one (`kept_rays`) | 2^22, 2^21, 2^20 points: 36.5, 33.0, 32.9 ms at 42.42, 42.39, 42.55 dB without noise |
| No features for a generator where there is none | 2.8 ms |
| Emitters that move: their light is asked anew, that of the others stays kept | the two lamps in the cabin go along; within 0.2 % of a source that asks everything (test) |
| The camera's shadow rays in a kernel of their own; an emitter chosen without an array | camera kernels 8.0 -> 4.6 ms at 4 samples |
| One direction to the lamps at a read point where the environment has no sun, and not four | 8 samples with one: 29.6 dB in 6.2 ms; 4 with four: 27.6 dB in 5.8 |
| 2^20 start points of the chains and not 2^22 (a setting of the experiment) | 50.5 -> 43.3 ms at the same image (0.02 dB); 2^19 loses 0.2 dB |
| The host: shapes followed all at once, chains that wait for nobody, the camera's quick way to read | 30.5 -> 25 ms |
| Links that would arrive through the own body are not made | 758,116 -> 327,695 links onto the ship at a build; 0.7 % of those that let something pass are lost with them; the image has the same 42.91 dB |
| No source rays to chain patches, whose rows nobody reads (3,161 of the ship's 3,681) | 24.2 -> 21.3 ms |

## 4. A defect that was there before

The floor under the ship was 15 % too bright and more, with the borders of the patches to be seen, with 4,096 patches a sheet as with 256 (figure 3). The sky's light is read from a map of the patch, and the shadow that the moving ship takes from it was in that map: a patch of 1.3 m is large beside such a shadow. The map now stays that of the light past the shapes that stand, and the camera asks at its read point what a moving shape takes (`SkyMap.taken`). Test: under a ball that moves over a floor the light is 0.23 % off pixel by pixel, 1.2 % with the maps alone, and right in the mean to 1e-5. Without noise the Spaceship went from 42.53 to 42.91 dB.

## 5. The Dining Room on the same code

| by default, with the Reconstructor | before (worklog 154B) | now |
| --- | --- | --- |
| ms a frame, 4 samples | 18.18 | 18.08 |
| PSNR, 1 sample, dB | 36.22 | 36.09 |
| PSNR, 4 samples, dB | 39.13 | 38.97 |
| PSNR, 64 samples, dB | 39.87 | 39.80 |
| blocks of 8 x 8 pixels, 4 samples, % | 6.16 | 6.17 |

The shadows that the camera asks bring noise that this scene's Reconstructor was not trained on; it was not trained again. On the way one ray and not four into every field of the sky after a move was tried: the Dining Room lost its windows (blocks 7.3 %), and it was put back.

## 6. What is left, measured

- Of the squared error without noise 53 % lies behind the glass, 32 % on the ship, 13 % on the floor. The cabin is 12 to 21 % too dark: without a generator the light of three and more bounces is missing. Without the error behind the glass the image would have 46.2 dB. The generator of worklog 140A for this scene (`spaceship_1.pt`) asks for inputs that the first-hit renderer does not make (`sight`).
- At 4 samples the kernels work 16.8 ms of a frame of 22 to 24: the device waits for the host.

## 7. What this does not do

- One motion of the whole ship, one seed, three frames for the images. The motion was chosen here; the scene has none.
- Views, network and comparison are of one scene; nothing says how the network does with other light.
- The noise and the time of the camera were judged at 4 to 16 samples; more were not tried.
- What is kept within a body that moves was found at another pose and equals a new start up to rays that graze something (test: 0.3 % of a patch's directions in the mean at most).

## 8. Errors on the way

- Kernels timed right after a compilation came out up to three times too slow (the device's clock falls in the meantime): a first table of the camera's parts was thrown away and measured again.
- A comparison with 31 dB was one against a reference in which the two lamps had stayed behind.
- The reordering of rays (SER) was taken for the reason why NRC's path tracer is cheaper a sample; without it that takes 4.95 ms in place of 4.87.
- `shape.surface_area()` of Mitsuba does not come back in this environment; the sizes of the patches are derived from those of worklog 140.

## Tests

65 of 65 test files OK (`8f88aba4`, on an exported copy). New: `tests/test_coflo_glass_kernels.py`; new cases for bodies, their kept relation, links from behind the own body, emitters that move, and shadows of moving shapes. Two tests of the relation ask for equality to the last bit and run with nothing kept for moving bodies; tests of the sky's maps leave out the patches whose shadow the camera asks.

## Addendum, 2026-12-30: the device hardly waits for the host (a correction of section 6)

Section 6 says "At 4 samples the kernels work 16.8 ms of a frame of 22 to 24: the device waits for the host." The first half was measured, the second half was concluded from it and is wrong. The 16.8 ms are our own kernels and rays, without torch's work on the device, and the frame beside them (24.1 ms) was made longer by the events around every launch. The owner asked why the Spaceship should wait where the Dining Room does not, on the same code.

Measured on `9d2e7828` with `experiments/coflo158/waiting.py`, the same script for both scenes, 4 samples, no Reconstructor, the camera's rays sent off early (`update(view=)`), local RTX 5080, medians of 40 frames:

| | Spaceship | Dining Room |
| --- | --- | --- |
| frame, nothing marked inside, ms | 20.5 | 19.9 |
| the device works (all kernels by the profiler, rays by events), ms | 17.8 | 18.2 |
| .. of it rays | 9.3 | 7.3 |
| the rest: gaps between the pieces of work and any waiting, ms | 2.7 | 1.7 |
| how far the device is behind the host at the ends of the stages before the image, ms | 1.9 to 5.8 | 0.8 to 3.5 |

At no end of a stage had the device run out of work. Waiting within a stage is not excluded by this; with the gaps between the pieces it is 2.7 ms at most. So no 5 to 7 ms are to be had there. The Dining Room's frame is longer here than in section 5 (18.1 ms with the Reconstructor); whether that comes from the rays sent early or from the later code was not looked into.
