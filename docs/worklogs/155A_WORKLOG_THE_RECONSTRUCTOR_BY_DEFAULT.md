# WL155A — The Reconstructor by default

Append-only record. A suffix of WL155, whose option becomes the default here; the number is provisional, the owner classifies.

- Date: 2026-12-29, 12:20 to 15:00. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29: "그럼 우리 Reconstructor를 기본값으로 켜줘", after the comparison with the OptiX AI denoiser (addendum of worklog 155). The three economies `small`, `clusters` and `sky="points"`, about which the same question had been put, are not named in the answer: they stay off by default.
- **What kind of progress this is:** the image. The frame takes 0.6 ms more. The selective update of the learned Global factors is not touched.
- Code: canonical (`coflo/`), branch `wl155a_reconstructor_by_default`, measured commit `2723661f`, from `25c5a0fe`. The generator is that of WL150, not trained again.
- Development measurements. No protocol was frozen and no verdict is given. The default is adopted by the owner's words above; nothing else is closed or adopted by this file.
- Evaluation: `evaluation/155A/`. Scripts: `experiments/coflo155a/`; trials and raw data in `results/coflo155a/` (not tracked).

## 1. Result

Moving Dining Room, 512 x 512, one image a frame, mean of frames 0, 16 and 32 against 8,192 path-traced samples; frames: medians of 80, all five groups move, nothing awaited inside.

| PSNR, sRGB, white at 1, dB | default settings, without it | default settings, with it (now the default) | the three economies, without it | the three economies, with it |
| --- | --- | --- | --- | --- |
| 1 sample a pixel | 17.60 | 33.39 | 25.71 | 36.21 |
| 2 samples a pixel | 21.34 | 35.56 | 29.02 | 38.03 |
| 4 samples a pixel | 23.80 | 36.98 | 31.54 | 39.14 |
| 8 samples a pixel | 25.64 | 37.82 | 33.38 | 39.62 |
| 16 samples a pixel | 27.23 | 38.30 | 34.46 | 39.80 |
| 64 samples a pixel | 31.49 | 39.12 | 35.45 | 39.92 |

| ms a frame | default settings, without it | default settings, with it | the three economies, without it | the three economies, with it |
| --- | --- | --- | --- | --- |
| 1 sample a pixel | 118.4 | 119.0 | 17.82 | 18.41 |
| 2 samples a pixel | 118.7 | 119.1 | 18.32 | 18.94 |
| 4 samples a pixel | 119.2 | 119.6 | 19.25 | 19.89 |

By the OptiX AI denoiser, on the same images as they are (which have the camera's box filter, see the addendum of worklog 155): 30.28, 32.50 and 34.47 dB at 1, 2 and 4 samples in the default settings, 33.52, 34.60 and 35.24 with the three economies.

## 2. What "by default" is

- `FirstHitRenderer(reconstructor="auto")`: the renderer looks whether a network is kept for its scene, and `image()` then filters by it. A network holds for the scene that it was trained on and for no other (worklog 155: the weights of another scene made the image worse than it was), so the file is found by the scene, not by a path: `coflo/rendering/networks/<name>_<mark>.pt`, where the mark is a hash of the shapes as
  they were loaded. Poses, lights, patches and cameras do not change it. It takes 2.4 ms for the 269,536 triangles of the Dining Room, once for a renderer.
- The Dining Room is the only scene that has a network. Every other scene (LR3, BMW27, the Spaceship, the synthetic ones) keeps its image as it is, and `renderer.unreconstructed` says why. So does an image that Mitsuba traces, one of more than 64 samples a pixel, and one of less than 9 pixels a side (whose borders cannot be mirrored: it came out as not-a-number before).
- `image(reconstructor=None)`, or a renderer made with `reconstructor=None`, gives the image as it was. The parts of an image (EMIT, L1, H) are always those that were traced, and `image()` says whether it filtered (`reconstructed`).
- The scripts of worklogs 150 to 154 measure states by images: they now ask for the image as it is, and measure what they measured. The Playground draws through its own camera and has no Reconstructor.

## 3. One network for both settings

The network of worklog 155 had seen images of the three economies alone. In the default settings one light sample a pixel asks sun and sky together, and the image is far noisier; there it gave 26.15, 28.38 and 29.55 dB at 1, 2 and 4 samples and lost 6.4 % of the light at one. So 400 views were made in the default settings (as those of worklog 155: in the second half the light stands at any angle, and in every other group of five there the objects are
turned too), and one network was trained on them and the 800 of worklog 155 together, every tenth left out: 45,000 steps in 15 minutes.

| 4 samples against the same state without noise, dB | default settings, without it | network of worklog 155 | new network | the three economies, without it | network of worklog 155 | new network |
| --- | --- | --- | --- | --- | --- | --- |
| as the scene has it | 23.8 | 29.5 | 37.0 | 31.9 | 43.3 | 43.5 |
| light at 60 degrees | 22.7 | 27.7 | 34.6 | 37.6 | 46.0 | 45.4 |
| light at 90 degrees | 23.2 | 29.2 | 35.4 | 33.0 | 42.4 | 42.3 |
| light at 140 degrees | 23.7 | 29.3 | 36.7 | 30.7 | 42.4 | 42.3 |
| light at 295 degrees | 27.1 | 30.4 | 37.0 | 35.3 | 50.6 | 50.8 |
| objects turned | 23.7 | 29.5 | 36.1 | 31.9 | 41.7 | 41.4 |

With the three economies the new network is as good as the former one against the reference (36.21, 38.03 and 39.14 dB for 35.86, 37.95 and 39.13), and at one of the turned lights 0.7 dB worse.

**More samples than it was trained with.** The networks learn from images of 1, 2 and 4 samples and are told how many there are. Told of 64, the new one gave 38.94 dB, less than for 4 samples. An image of more than 4 samples is now told as one of 4: 39.62, 39.80 and 39.92 dB at 8, 16 and 64, the better the more samples.

## 4. A defect of worklog 154A, found on the way

Since worklog 154A more patches count as covered in part, and what such a patch sends is worked out from a table of its directions: 0.3 GB more while a state of the default settings is composed. The second state of a series then found no place for an array of 1 GB in one piece, although 12 GB, the bound of the runs on this PC, were not used up, and the renderer stopped. With the three economies, which 154A had measured, a state is far smaller and
nothing was seen. That array is now allocated before the tables (`coflo/transport/coupling_kernel.py`): 14 frames of the motion run with 10.4 GB at the most, with the Reconstructor and without it. A longer series with changing numbers of samples still ran out of memory by fragments under this bound; the times of the default settings in section 1 were therefore taken in a process of its own for each number of samples. (An allocator that does not split blocks of more than 256 MB keeps such a series alive, but a frame then takes 192 ms.) The card has 16 GB; without the
bound nothing of this was tried.

## 5. What this does not do

- No scene but the Dining Room has a network. Another one needs views (about 20 minutes on this card) and a training (10 to 15) of its own.
- It takes some light away with the noise: 99.1 % of the reference's light are left in the default settings at 4 samples, 99.8 % with the three economies.
- It was judged on single frames against the reference, and on turned lights against the same state without noise. Moving edges were looked at in the film of worklog 155 alone, with the former network.
- What a state lacks is not seen better or worse by it: errors of states are measured without it, here as before.

## 6. What a frame costs whatever its samples

Asked by the owner on the same day ("1spp에서 있는 고정 비용이 원인인 것 같거든? 한번 확인해볼래?"); measured on the same commit with the three economies, nothing built. Notes and raw data: `results/coflo155a/NOTES.md`.

- 18.5 ms at 1 sample, 19.8 at 4: 0.44 ms a sample and about 18 that do not depend on the samples, 16.4 of them the state. By the device's clock: coupling 4.3, relation 3.1, generator 2.9, source 2.1, responses 1.4, joins 0.9, chains 0.6, form factors 0.4, edit 0.35; the image 2.5 at 1 sample.
- One lamp moves: 17.5 ms; all five groups: 18.5. The state is composed as a whole whatever moved, and every shape that stands elsewhere than where it was loaded counts as moving in the relation, also while it stands. From a frame to the next the light of 3.0 % of the patches changes by more than 1 % when one lamp moves, of 11.7 % when all five groups do. The learned factors are renewed for 77 of 4,055 patches; what is done again for all is their composition.
- The device stands still for about 1.9 ms of a frame, which is some 680 pieces of work.
- To leave out the patches that the camera does not read in the last coupling gains nothing (3.16 and 3.08 ms, the frame longer by 1 ms): the 0.6 to 0.9 ms that worklog 152 expected are not there.
- An image of 8 samples takes 9.8 ms where one of 4 takes 3.2 (without the Reconstructor): more than 2^20 records are not read by one launch. With that bound lifted it took 5.0.

## Tests

57 files OK, none not (every test file of the package, on an exported copy of `2723661f`).

## Correction of 2026-12-30: the OptiX denoiser had wrong guides

The albedo and normals that OptiX was given in the Dining Room were wrong: with Dr.Jit's `AtomicReduceLocal` on, float32 sums of a film are wrong on the RTX 5080 (normals up to 1.17 long). Found by two sessions on 2026-12-30; denoised again with right guides (`results/state_numbers/walls/out/denoised6_5080.npz`, not tracked), means of frames 0, 16 and 32, sRGB, white at 1:

| | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- |
| NRC, 64 samples | 39.00 -> 39.14 | 0.00630 -> 0.00610 | 0.9807 -> 0.9836 |
| NRC, 16 samples | 36.61 | 0.00781 | 0.9761 |
| path tracing, 64 samples | 39.90 | 0.00505 | 0.9827 |
| path tracing, 16 samples | 36.77 | 0.00706 | 0.9736 |
| ours, 4 samples, tent filter, OptiX | 36.10 -> 36.14 | 0.00698 | 0.9765 |

Numbers of OptiX above are to be read with that. The other settings with OptiX in this file were not denoised again.
