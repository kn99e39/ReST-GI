# WL158A — The light of an image sample by sample, for the Reconstructor

Append-only record. A suffix of WL158, whose change of the camera had cost the Dining Room its lead; the number is provisional, the owner classifies.

- Date: 2026-12-30, 00:05 to 02:20. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-30: "Spaceship에서 4 spp를 NRC 64 spp보다 뛰어나게 만들어. error와 PSNR 모두. 그리고 추가로, SSIM도 같이 평가해주라. 이건 Dining Room도 포함이야."; the Spaceship's part was then put off until its generator has been trained; "2, 3 진행해줘." (01:53) to: the Dining Room's new network as the default, and the merge.
- **What kind of progress this is:** image quality at the same number of samples. **Runtime Optimization:** none, a frame takes 0.3 ms more at four samples (a first run of these times gave 0.4; one that ran beside other work of this PC gave 1.6 more with and 1.3 more without the Reconstructor and was not used). **Global Factor Selective Reuse:** nothing changed.
- Code: canonical (`coflo/`), branch `wl158a_four_samples`, from `7aa8f57f` to `5b8d9ac1`.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed by this file.
- Evaluation: `evaluation/158A/`. Scripts: `experiments/coflo158/`; raw data in `results/spaceship/` (not tracked).

## 1. Result

The Dining Room in motion (512 x 512, five groups move), means of frames 0, 16 and 32 against 8,192 path-traced samples, as shown (sRGB, white at 1), one image a frame:

| | ms a frame | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- |
| NRC, 64 samples, OptiX denoiser of the same PC | 22.1 (its guides not counted) | 39.00 | 0.00630 | 0.9807 |
| ours, 4 samples, worklog 154B | 18.2 | 39.13 | 0.00596 | 0.9808 |
| ours, 4 samples, after worklog 158, the same network | 18.1 | 38.97 | 0.00605 | 0.9800 |
| **ours, 4 samples, now** | **18.4** | **39.45** | **0.00572** | **0.9820** |
| ours, 2 samples, now | 17.1 | 38.49 | 0.00630 | 0.9792 |
| ours, 1 sample, now | 16.5 | 36.63 | 0.00737 | 0.9726 |

Four samples are ahead of the reference point by all three measures, in each of the three frames. Over twelve seeds of the camera at frame 16 (`steady.py`): 39.20 to 39.44 dB, 0.00574 to 0.00581, 0.9820 to 0.9824 (the network before: 38.72 to 38.93, 0.00608 to 0.00613, 0.9800 to 0.9805). From seed to seed a pixel changes by 1.40 of 255 (rms) in place of 1.53.

Our network was trained on this scene, OptiX was not.

## 2. What was done

- **The camera leaves the light sample by sample** (`KernelCamera(apart=True)`): emitters, direct light, the light read from the state, and where in the pixel each ray went through.
- **The Reconstructor filters another image** (`tell_samples`). Before, a pixel was the mean of its own samples, a box, and the network had to make the edges of the reference's pixel filter, a tent over 3 x 3 pixels, out of it. Now it is the mean of all samples under that tent: some nine of them count for a pixel where four were its own. Beside what it was told before the network gets the mean of the pixel's own samples and how far samples lie apart (32 numbers in place of 24). Networks that are told 24 numbers work as before.
- **Two directions to the lamps** at a read point where the environment has no sun, in place of one (`SkyMap(suns=None)`). The Spaceship at four samples, before any filtering: 26.4 dB by the pixels' own samples with one direction, 29.4 under the tent, 30.0 with two directions, 30.1 with four; each step costs about half a millisecond.
- A network for the Dining Room was trained on 800 views of the present renderer (the seeds of worklog 155; 30,000 steps, 12 minutes) and takes the place of the one before in `coflo/rendering/networks`.

## 3. Errors on the way

- **After the merge of worklog 158 the Dining Room was behind the reference point** (38.97 against 39.00 dB), since its network had not been trained on the noise of the shadows that the camera asks for now. The table of that worklog showed it; it was not pointed out to the owner at the time.
- **The first training was no training.** Light below zero is possible since worklog 158 (what moving shapes take of the sky is subtracted, and is noisy). Below -1 the loss had no logarithm: `nan`. With that mended the loss still stood at .009 for 14,000 steps and then broke down. The logarithms of the filter's weights had run to 13,000 by step 70: the images that the network gets are nearly right already, the quickest way down is to copy the pixel, and then no gradient comes through any more. They are held to about 20 by a term of the loss now (`train.py`, HELD); the loss went to .0015.
- An answer to the owner said that the device waits 5 to 7 ms for the host in the Spaceship. It does not: see the addendum of worklog 158.

## 4. Measured beside it

**Other scenes** (`other_scenes.py`; no generator; four samples against the same state without noise):

| dB | Spaceship | LR3 |
| --- | --- | --- |
| as it is, the pixels' own samples | 27.0 | 25.9 |
| as it is, all samples under the tent | 30.0 | 28.4 |
| the Dining Room's present network | 31.8 | 31.9 |
| the Spaceship's own network of worklog 158 (24 numbers) | 37.0 | |

The tent helps in both; a network of another scene does not do. None was trained for them here.

**The Spaceship with a generator** (`dry_generator.py`, untrained weights of the present kind, so the image means nothing): it renders, but a frame at four samples takes 38.8 ms and not 20.1. Of 4,551 patches 2,880 have their factors c and a made again at every frame, since the whole ship moves and turns; without the octaves of the position 765.

**A stain on LR3's sofa, seen by the owner, and the price of a direction** (`results/spaceship/sofa_price.py`; the light scattered twice, no generator): the rounded edge of the armrest is 15.2 % too bright with `price=4e-5`, the default, and 0.4 % too dark with 2e-5; its small patches are among those whose directions the rule of worklog 156 does not keep, and light spread evenly over a rounded patch is a stripe. In the whole image it hardly shows (blocks 7.75 and 7.69 %). In the Dining Room 2e-5 changes nothing in the image (39.46 dB) and costs 3 ms a frame (18.4 to 21.5). The default was not changed: the owner decides. The wall right above the sofa's back is 23 % too bright with every price; why is not known.

## 5. Limits

- One scene, one motion, three frames; the network's weights belong to this scene.
- Views of the training never hold the poses of the comparison, but they are of the same room.
- The reference point is NRC's SDK with the OptiX denoiser at rest settings, not the paper's code.
- What flickers was measured where nothing moves; the film (`evaluation/158A`) was looked at, not measured against a path-traced one. Its pixels' second differences in time are 2.06 of 255 in the mean, with the network before 2.17.

## Tests

65 of 65 test files OK (`5b8d9ac1`, on an exported copy). New: what a network of samples is told, against sums over all pairs of a pixel and a sample; the camera's samples, whose means are the image to 1e-12.

## Correction of 2026-12-30: the OptiX denoiser had wrong guides

The albedo and normals that OptiX was given in the Dining Room were wrong: with Dr.Jit's `AtomicReduceLocal` on, float32 sums of a film are wrong on the RTX 5080 (normals up to 1.17 long). Found by two sessions on 2026-12-30; denoised again with right guides (`results/state_numbers/walls/out/denoised6_5080.npz`, not tracked), means of frames 0, 16 and 32, sRGB, white at 1:

| | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- |
| NRC, 64 samples | 39.00 -> 39.14 | 0.00630 -> 0.00610 | 0.9807 -> 0.9836 |
| NRC, 16 samples | 36.61 | 0.00781 | 0.9761 |
| path tracing, 64 samples | 39.90 | 0.00505 | 0.9827 |
| path tracing, 16 samples | 36.77 | 0.00706 | 0.9736 |
| ours, 4 samples, tent filter, OptiX | 36.10 -> 36.14 | 0.00698 | 0.9765 |

**This file said that four samples of ours are ahead of NRC with 64 by all three measures. By PSNR and mean error they are (39.45 dB, 0.00572). By SSIM they are not: NRC has 0.9836, ours had 0.9820 here and has 0.9820 at worklog 158E.** The other settings with OptiX in this file were not denoised again.
