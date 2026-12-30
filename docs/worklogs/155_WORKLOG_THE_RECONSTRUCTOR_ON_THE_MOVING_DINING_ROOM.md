# WL155 — The Reconstructor on the moving Dining Room

Append-only record. A new number, since the reconstruction of the denoising track meets the first-hit image for the first time; the number is provisional, the owner classifies.

- Date: 2026-12-29, 00:07 to 02:30. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29, 00:07: "우리 Reconstructor를 적용한다면 frametime과 psnr이 어떻게 바뀌는지를 보고 싶은데. 가능할까? 될 수 있으면 Reconstructor도 최적화 해줘."
- **What kind of progress this is:** Runtime Optimization, and the image. The selective update of the learned Global factors keeps its rule and its tolerance; section 4 tells what changed in how it is carried out.
- Code: canonical (`coflo/`), branch `wl155_reconstructor`, measured commit `0b696ca6`, from `a124b8bb`. Options as in worklog 152 (`small=0.04`, `clusters=True`, `sky="points"`), all off by default; the Reconstructor is a further one, off by default as well. The generator is that of WL150, not trained again.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/155/`. Scripts: `experiments/coflo155/`; trials, networks and raw data in `results/coflo155/` (not tracked).

## 1. Result

| ms a frame, all five groups move, nothing awaited inside (medians of 80 frames, by turns) | as it is | Reconstructor, light | Reconstructor, folded | Reconstructor, full | OptiX AI denoiser |
| --- | --- | --- | --- | --- | --- |
| 1 sample a pixel | 17.54 | 18.10 | 18.05 | 18.15 | 18.87 |
| 2 samples a pixel | 18.15 | 18.60 | 18.63 | 18.77 | 19.47 |
| 4 samples a pixel | 19.02 | 19.53 | 19.56 | 19.69 | 20.35 |

| PSNR, sRGB, white at 1, dB | as it is | Reconstructor, light | Reconstructor, folded | Reconstructor, full | OptiX AI denoiser |
| --- | --- | --- | --- | --- | --- |
| 1 sample a pixel | 25.70 | 35.36 | 35.72 | 35.79 | 33.46 |
| 2 samples a pixel | 29.00 | 37.44 | 37.75 | 37.84 | 34.55 |
| 4 samples a pixel | 31.50 | 38.64 | 38.83 | 38.98 | 35.17 |

| PSNR, gamma 2.2, white at the 97th percentile, dB | as it is | Reconstructor, light | Reconstructor, folded | Reconstructor, full | OptiX AI denoiser |
| --- | --- | --- | --- | --- | --- |
| 1 sample a pixel | 24.28 | 34.41 | 34.76 | 34.81 | 32.52 |
| 2 samples a pixel | 27.44 | 36.49 | 36.78 | 36.86 | 33.49 |
| 4 samples a pixel | 29.86 | 37.69 | 37.88 | 38.03 | 33.95 |

One image a frame, the same rays in all columns, mean of frames 0, 16 and 32 against 8,192 path-traced samples. The image of the same state without noise, with the reference's pixel filter, has 40.6 dB (worklog 152): what is missing there is the state's error, which the Reconstructor is not trained to hide.

| 4 samples | as it is | Reconstructor, light | Reconstructor, folded | Reconstructor, full | OptiX AI denoiser |
| --- | --- | --- | --- | --- | --- |
| median pixel's error, % of the image mean | 1.19 | 1.08 | 1.07 | 1.07 | 1.10 |
| relative L2 of the pixels, % | 29.58 | 18.78 | 17.89 | 16.91 | 23.33 |
| light of the image, % | 99.94 | 99.44 | 99.49 | 99.54 | 99.39 |

| left from image to image of what stands still, rms in steps of 255 | as it is | Reconstructor, light | Reconstructor, folded | Reconstructor, full |
| --- | --- | --- | --- | --- |
| 1 sample a pixel | 11.08 | 2.98 | 2.78 | 2.75 |
| 2 samples a pixel | 7.05 | 1.99 | 1.86 | 1.85 |
| 4 samples a pixel | 4.57 | 1.39 | 1.32 | 1.32 |

The OptiX AI denoiser is that of NVIDIA, trained by its maker on other scenes. It is a general one, while the Reconstructor was trained on this scene: the two columns do not say which method is better. It got albedo and normals of 256 samples a pixel from Mitsuba, whose making is not in its time; its frame is ours plus the denoiser by itself.

## 2. What was done

The Reconstructor is the one of the denoising track (worklog 118A there, its mode U): 24 numbers a pixel, all from the image's own rays (the logarithms of the camera's light and of the state's, mean normal, distance and albedo of the first hits, the spread of the albedo, the number of samples, and which share of the samples of a pixel and its neighbours lie on
the same shape), a network of 216,214 parameters, and a filter of three passes of 5 x 5 pixels whose weights are not negative and sum to one, others for the camera's light and for the state's. `coflo.rendering.reconstructor` holds it for the first-hit camera; with the weights of that track it gives the same numbers to the bit (on the CPU, `results/coflo155/compat_cpu.py`).

Its weights belong to a scene: those of the SSS scene make the images here worse than they are (27.75 dB in place of 31.56 at 4 samples). So it was trained on the Dining Room, with images of our own renderer:

- 800 views. The five moving groups at random places of their ways; every other time the scene's camera moved and turned a little, else a camera somewhere in the room. From view 400 on also the light turned to any angle, and every other time the chairs and the things on the table turned.
- What it is to give is the image of the same state with 256 samples and the pixel filter of the reference (a tent). Path-traced images are not used, so it learns to take away noise, not the state's error.
- 30,000 steps of 12 crops of 128 x 128 pixels, nine to ten minutes for each network on this card.
- The three frames that are measured, and the angles of section 3, are not among the views.

**Faster, with the same weights.** At 4 samples the full network took 1.39 ms by itself, now 0.63:

| the device's own time, full network, 4 samples, ms | before | after | what was slow |
| --- | --- | --- | --- |
| what the network is told | 0.20 | 0.07 | 24 stores of two bytes a pixel, 48 bytes apart from pixel to pixel: now three wide ones; the shapes of a pixel's samples are read at once |
| the layers | 0.79 | 0.43 | convolution and ReLU are one call of cuDNN; a level is brought to the finer one and put before it by one kernel, in place of two of torch's |
| the filter, three passes | 0.42 | 0.13 | it read the 1,600 weights of the network's last layer from a buffer at every pixel. They are constants of the kernel now, compiled for the network |
| all of it | 1.42 | 0.63 | |

(`results/coflo155/parts.log`, `parts3.log`. The filter's 150 weights a pixel, whose writing was half of the network's time, 0.68 of 1.35 ms, were never written down in this code: the kernel that filters makes them.) Two smaller networks, "folded" and "light", take 2 x 2 pixels as one place.

| ms, the step after the image by itself | Reconstructor, light | Reconstructor, folded | Reconstructor, full | OptiX AI denoiser |
| --- | --- | --- | --- | --- |
| 1 sample a pixel | 0.44 | 0.50 | 0.61 | 1.33 |
| 2 samples a pixel | 0.45 | 0.51 | 0.61 | 1.33 |
| 4 samples a pixel | 0.46 | 0.52 | 0.63 | 1.33 |

## 3. Where it was not trained

| 4 samples against the same state without noise, dB | as it is | Reconstructor, light | Reconstructor, folded | Reconstructor, full |
| --- | --- | --- | --- | --- |
| as the scene has it | 31.9 | 42.5 | 42.9 | 43.3 |
| light at 60 degrees | 37.6 | 44.5 | 44.4 | 46.0 |
| light at 90 degrees | 33.0 | 41.8 | 42.0 | 42.4 |
| light at 140 degrees | 30.7 | 41.7 | 42.0 | 42.4 |
| light at 295 degrees | 35.3 | 49.7 | 50.3 | 50.6 |
| objects turned | 31.9 | 41.0 | 41.1 | 41.7 |

The angles of the light were left out of the training with 4 degrees around each. In a first training all views had the light as the scene has it. Then the folded network failed with the light at 60 degrees: 35.8 dB, less than the image as it is (37.6); it blurred the stripes that the blinds throw on a part of the wall where it had never seen any. The full network did not fail there (43.4).

## 4. One pose of 41 took 29 ms

Found on the way, without the Reconstructor: on a path of 41 poses one frame a lap took 29 to 30 ms in place of 19. A build makes the learned factors again that no longer hold. It had lanes for an eighth more than the build before had needed; at that pose 209 were needed and 203 there, so the whole state was composed twice. Worklog 152 measured 40 poses, and none of them did
this.

How many factors no longer hold is now asked at the start of the composition, half a frame before they are made: the answer has arrived by then (the host waits for 0.01 ms), and exactly those are made again, none for nothing. In three runs of three laps each, by turns, the slowest frame went from 29.1 to 29.9 ms down to 20.2 to 20.4, the median from 19.4 to 19.2. Which factors no longer hold is judged as before (tolerance 0.1).

## 5. What this does not do

- A network for a scene: another scene needs views and a training of its own. Nothing here says how it does on LR3, BMW27 or the Spaceship.
- It is judged by images of single frames. What stands still flickers less than without it (section 1); how a moving edge behaves from frame to frame is shown by the film of the package and not measured.
- It takes noise away and with it some light: 99.5 % of the reference's light are left at 4 samples (99.9 % without it).
- With 1 sample a pixel thin things (the wires of the chairs, the cords of the lamps) are guessed from few hits: see the crops.
- The errors of the states are measured on images without the Reconstructor, here as before.

## Tests

57 files OK, none not (every test file of the package, on an exported copy of `49b2c847`; the package at the measured commit is the same, but for the scripts and a document. After the measurement a comment in `half.cuh` was corrected; the tests of the Reconstructor and of the camera were run once more).

## Addendum, 2026-12-29

The work ended at 02:20, not at 02:30 as the head of this record says.

## Addendum, 2026-12-29: the OptiX denoiser with the reference's pixel filter

The columns of the OptiX AI denoiser in section 1 are not a comparison of like with like. It was given images with the camera's pixel filter, a box, and a denoiser keeps the filter of what it is given, while the reference has a tent, which the Reconstructor was trained to give. Our own image without any noise has 35.6 dB with the box and 40.8 with the tent, so the denoiser could not have come above about 35.6 dB there. Measured again at `bb943f56` (that is with worklog 154A; the Reconstructor was not trained again), also with images whose samples lie as the tent weighs them:

| PSNR, sRGB, white at 1, dB | 1 sample | 2 samples | 4 samples |
| --- | --- | --- | --- |
| as it is, box (the camera's) | 25.71 | 29.02 | 31.54 |
| as it is, tent | 24.90 | 28.58 | 31.90 |
| OptiX AI denoiser, box | 33.54 | 34.63 | 35.23 |
| OptiX AI denoiser, tent | 32.90 | 34.70 | 36.10 |
| Reconstructor, full | 35.86 | 37.95 | 39.13 |

One image a frame, mean of frames 0, 16 and 32. Against the better of its two columns the Reconstructor stays ahead by 2.3, 3.3 and 3.0 dB; section 1 had 3.8 at 4 samples. The difference lies at edges: at 4 samples, where the reference steps by more than .05 from a pixel to its neighbour (15.5 % of the pixels), it is 33.2 against 29.0 dB, elsewhere 42.5 against 42.2. The box made in the same way as the tent gives what the camera's own images give (31.59 for 31.54 dB at 4 samples, 35.33 for 35.23 by the denoiser), so the way in which the images are made takes nothing from it.

As before: the Reconstructor was trained on this scene and the denoiser was not; the denoiser had guides of 256 samples a pixel, whose making is not in its time (1.31 ms by itself here); both work on single frames, and the denoiser's temporal mode was not tried.

Script: `experiments/coflo155/same_filter.py`; images and numbers in `results/coflo155/same/` (not tracked). The package `evaluation/155/` is left as it was and shows the columns of section 1.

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
