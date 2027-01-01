# WL163 — External baselines on common scenes, for figures and tables

Append-only record. The number is provisional, the owner classifies.

- Date: 2026-12-31, 10:20 (order) to 17:15. Machine: the local PC (RTX 5080 16 GB, driver 610.88, Windows 11), nothing on a server.
- Authority: the owner: "일단 피어 세션들에게 양해를 구한 다음, 5080을 받아 베이스라인들을 싹 다 돌려보자고. 이건 실제로 figure 및 table에 들어갈 확률이 높으니 결과 오염 나지 않게 잘 해." DDGI stays with the Dining Room ("아냐 일단 놔두자", about 15:40).
- Protocol, frozen before the runs it governs: `experiments/external_baselines/benchmark/PROTOCOL.md` at b4c8f779 (stage 1), amendments 1 and 2 at ce9a215c, 3 at 9f9020ff; amendment 4 was written after all runs and changes none. No threshold was set and no verdict is given. **Ours was not run.**
- Raw data: `C:/Projects/Baseline_Benchmark` (not tracked). Package: `evaluation/163/`.

## 1. What was run

2,672 runs, none failed, none beside another program where that counts. Two sealed motions and one sealed camera a scene; 12 of 48 frames scored; 3 seeds, at some numbers of samples 8; times apart from images, five times over in turns. Path tracing at 16 and 64 samples was timed in both sessions of the day: at most 1.4 % apart in all four scenes.

| | Dining Room | three Spaceship scenes | Living Room 3 |
| --- | --- | --- | --- |
| Path tracing, NRC (SDK v0.15), ReSTIR PT Enhanced (Falcor 9.0) | yes | yes | yes |
| DDGI (RTXGI 1.3.7), TransGI (our reproduction) | yes | no | no |
| DNR, NeLT, NIRC | not begun: the owner decides after these results | | |

## 2. Result at 60 frames a second

With OptiX, its 1.3 ms included, the run with the least error E that fits into 16.7 ms; nothing interpolated. PSNR of the shown image in dB, E in brackets.

| | Dining Room | Spaceship | pillars | pillars, bright floor | Living Room 3 |
| --- | --- | --- | --- | --- | --- |
| Path tracing | 36.9 (.0109) | **38.2 (.0098)** | **38.0 (.0055)** | **37.9 (.0022)** | **34.7 (.0021)** |
| NRC | **38.8 (.0069)** | 36.7 (.0106) | 36.3 (.0063) | 36.5 (.0026) | 31.9 (.0035) |
| ReSTIR PT Enhanced | 32.6 (.0291) | 32.4 (.0463) | 32.3 (.0254) | 31.9 (.0105) | 31.4 (.0049) |
| the same, averaged frames | 33.1 (.0336) | 32.7 (.0439) | as above | as above | as above |
| DDGI, better setting | 33.1 (.0158) | | | | |
| TransGI | 32.7 (.0210) | | | | |
| TransGI, put together | 33.3 (.0158) | | | | |

Samples and times differ from cell to cell (`budget.md`), for only powers of two were run. Read off the curves at exactly 16.7 ms, NRC and path tracing have the same E in the three Spaceship scenes within 3 %, and path tracing 1.0 to 1.4 dB more PSNR; in the Dining Room NRC has 22 % less E and 1.0 dB more; in the living room path tracing has 42 % less E and 3.0 dB more.

- **Path tracing with OptiX is the strongest baseline in four of five scenes**, NRC in the Dining Room. Without a denoiser NRC is far ahead in the living room (64 samples, 16.6 ms: 28.7 dB; path tracing, 16 samples, 13.4 ms: 18.1).
- **What stays without noise** (blocks of 64 x 64 pixels, E_64 from independent trajectories, no denoiser): NRC .0001 in the Dining Room and in the ships, .0014 in the living room, where more samples hardly help it any more (32.3 dB at 128); DDGI .0045 to .0058 and TransGI .0044 in the Dining Room, where both stop near 33 dB.
- **ReSTIR PT Enhanced** has no error of its own in large blocks that can be told from noise, but for the Dining Room, where the setting that the rule took samples pixel centres only (.0007); it has more noise than the others at equal time. Three things weigh against it here: the images are small (one frame with one sample costs 2.4 to 4.6 ms), these scenes are cheap to sample directly, and it is judged frame by frame, while all samples of one of its frames share one place in the pixel; a renderer would follow it by a temporal filter. Full HD was not measured.

## 3. Found on the way

- **Falcor 9.0** contains ReSTIR PT Enhanced (its README and `ReSTIRPathTracing.h` name it). Three things had to be added or repaired for a fair run: Mitsuba's materials; the option that renews reused paths when things move (`temporalUpdateForDynamicScene`), which scripts could not reach and without which light lags behind the motion (Spaceship, development motion, 4 samples: light .907 of the reference, with it .960); and the environment seen directly, which grew brighter from frame to frame with more than one sample.
- **Round lamps:** the benchmark's program let a shadow ray end .01 % of its length before a light; the round lamp of the living room then hid up to 3 % of its own light. Repaired before any run of that scene (.09 %, as Mitsuba).
- **TransGI and denoisers:** Mitsuba's film gives neighbouring pixels common noise, which OptiX cannot remove. The first runs of TransGI with OptiX are not to be used (`transgi`); `transgiD` replaces them.
- **Living Room 3 has two surfaces in one plane** (wall and back of the shelf, 7.9 % of the pixels). Without them, seed 1, with OptiX: path tracing, 16 samples 34.8 to 35.4 dB, NRC, 32 samples 31.8 to 33.3, ReSTIR PT Enhanced, 2 samples 31.4 to 32.1; leaving out so many pixels alone gives about .35 dB. The order stays, the distance between path tracing and NRC falls from 3.0 to 2.1 dB. The reference has the choice of surface that our renderer will have too, which favours ours: a table with ours has to leave these pixels out or use a scene without the defect.
- The session that ran the chain ended at 15:31 and took it along; it was started again apart from the session at 15:35 and went on with what was finished. Only references of the living room were being made.

## 4. Limits

One card; one program for path tracing, NRC and DDGI, others for TransGI (about 4 ms of Python and Dr.Jit in its time by its own measurement) and ReSTIR. NRC and DDGI are NVIDIA's libraries in a renderer of ours. 512 x 512 and 640 x 360. The guides of the denoiser are free of noise and their cost is not counted, for every method alike. The settings of NRC and ReSTIR were chosen by the raw image, not by the denoised one. The three Spaceship scenes share motions and camera. Numbers of earlier worklogs (158, 162) are of another motion, on which settings were chosen, and must not be mixed with these.

## 5. Addendum, 2027-01-01: ours, the living room with its shelf off the wall, DNR (amendments 5 and 6)

The owner on the results above: "돌려", taken as ours on the same conditions, the living room again, and the baselines that are left. Run on 2026-12-31 from 19:46 to 21:22 and on 2027-01-01 from 01:45 to 02:08, the card given up by the other sessions; 1,845 more runs (ours 1,260, the living room by path tracing, NRC and ReSTIR PT Enhanced 328, times of path tracing 160, DNR 97), none failed, none beside another program. The numbers of section 2 for the living room are of the first scene and are replaced by those below (`C:/Projects/Baseline_Benchmark/lr3m`: all methods again, shelf 1 mm off the wall); those of path tracing are of its times without writing images.

The run with the least E within the time, denoiser included, nothing interpolated: PSNR in dB (E; samples, ms). Bold: the least E of a scene.

**16.7 ms**

| | Dining Room | Spaceship | pillars | pillars, bright floor | Living Room 3 |
| --- | --- | --- | --- | --- | --- |
| Path tracing | 36.9 (.0109; 16, 9.5 ms) | 38.2 (.0098; 32, 11.5 ms) | **38.0 (.0055; 32, 13.1 ms)** | **37.9 (.0022; 32, 13.3 ms)** | **35.0 (.0020; 16, 14.7 ms)** |
| NRC | 38.8 (.0069; 32, 12.2 ms) | 36.7 (.0106; 32, 10.9 ms) | 36.3 (.0063; 32, 10.8 ms) | 36.5 (.0026; 32, 10.8 ms) | 32.6 (.0027; 32, 10.0 ms) |
| ReSTIR PT Enhanced | 32.6 (.0291; 8, 11.6 ms) | 32.4 (.0463; 4, 9.6 ms) | 32.3 (.0254; 4, 13.5 ms) | 31.9 (.0105; 4, 13.9 ms) | 31.4 (.0048; 2, 9.8 ms) |
| Ours | **39.0 (.0056; 4, 14.9 ms)** |  |  |  |  |
| Ours, no generator | 33.7 (.0076; 8, 13.6 ms) | **38.7 (.0077; 4, 14.4 ms)** | 31.2 (.0287; 1, 15.4 ms) | 30.5 (.0125; 1, 15.3 ms) |  |
| Ours, OptiX instead of the Reconstructor | 35.3 (.0113; 4, 15.3 ms) |  |  |  |  |

**33.3 ms**

| | Dining Room | Spaceship | pillars | pillars, bright floor | Living Room 3 |
| --- | --- | --- | --- | --- | --- |
| Path tracing | 38.6 (.0073; 32, 17.5 ms) | 39.9 (.0063; 64, 21.1 ms) | 39.8 (.0036; 64, 24.5 ms) | **39.6 (.0015; 64, 24.5 ms)** | **37.4 (.0010; 32, 27.9 ms)** |
| NRC | 40.2 (.0048; 64, 22.2 ms) | 38.4 (.0069; 64, 19.2 ms) | 37.7 (.0042; 64, 19.2 ms) | 37.9 (.0018; 64, 19.3 ms) | 32.6 (.0027; 32, 10.0 ms) |
| ReSTIR PT Enhanced | 32.7 (.0287; 16, 18.9 ms) | 35.5 (.0235; 16, 33.1 ms) | 33.7 (.0182; 8, 25.2 ms) | 33.2 (.0076; 8, 26.0 ms) | 32.4 (.0040; 4, 17.9 ms) |
| Ours | **39.7 (.0045; 16, 21.6 ms)** | **41.5 (.0033; 16, 29.4 ms)** | 39.7 (.0027; 8, 27.9 ms) | 38.2 (.0015; 8, 27.7 ms) |  |
| Ours, no generator | 33.8 (.0073; 16, 18.0 ms) | 41.2 (.0033; 16, 25.1 ms) | **39.8 (.0024; 16, 29.1 ms)** | 34.6 (.0036; 16, 28.9 ms) |  |
| Ours, OptiX instead of the Reconstructor | 36.1 (.0078; 16, 20.3 ms) | 37.6 (.0072; 16, 28.0 ms) | 36.5 (.0053; 8, 27.5 ms) | 35.9 (.0026; 8, 27.4 ms) |  |

**80 ms, for what fits into neither:** living room: path tracing 39.0 dB (64 samples, 54.5 ms), NRC 32.6 (32, 10.0 ms; more samples do not help it), ReSTIR PT Enhanced 34.2 (16, 65.6 ms), ours through OptiX 32.5 (4, 74.5 ms) and 32.7 (16, 79.4 ms). Dining Room: DNR 27.5 dB (E .193; 1 sample, 38.9 ms), 27.8 at 8 samples and 236 ms.

- **Dining Room:** within 16.7 ms ours has the least error of all methods, within 33.3 ms the least E, while NRC has .5 dB more PSNR. Read off the curves at exactly the time of ours (4 samples, 14.9 ms): .9 dB more than path tracing, .2 dB less than NRC and 8 % less E.
- **Spaceship:** ours leads at both times. Without the generator it is as good and 4 to 5 ms faster: little light goes round here.
- **Pillars:** ours comes in at 18 ms and more; within 33.3 ms it has less E than path tracing at the same PSNR.
- **Pillars and bright floor:** path tracing leads; ours is 1.4 dB behind it and .3 dB ahead of NRC within 33.3 ms, and needs its generator (without it 34.6 dB).
- **Living room:** ours is behind. A frame takes 73 ms, of which 36 are the light of the lamp, asked anew in every frame, for the scene has no environment ([plan](../plans/ROOM_LIT_BY_LAMPS_FRAME_TIME.md)). In that time path tracing with OptiX reaches 39 dB. What stays of its error without noise is smaller than NRC's (E_64 .0005 against .0013), larger than that of path tracing. Without the generator the image has 37 % of its light. There is no Reconstructor for this scene yet.
- **DNR** has the largest error of all in the Dining Room, and it does not fall with samples (E_64 .016 throughout): it is its network's.
- **Limits of ours here:** weights, partition and Reconstructor are trained on each scene, the other methods but TransGI and DNR are not; the Dining Room's Reconstructor is older than its present partition; through OptiX ours is compared under another pixel filter than the references of the first four scenes have. Ours was run with at most 16 samples, NRC and path tracing with up to 128.
- **NeLT** is being trained for the living room on LabServer69 since 2027-01-01 02:25 (its clock; amendment 7), until about 6 January. **NIRC** was not run.

## 6. Correction, 2027-01-01: the time of ours in the living room (amendment 8)

The times of ours in the living room in section 5 are too long by about 10 ms, through a defect of `ours_run.py`: the vase, which stands still, was moved by a rounding of 1.5e-13 m, and the renderer did the work for a moving thing in every frame. All 140 runs were made again from 02:44 to 02:54 with the vase where it stands, alone on the card. The images have not changed (PSNR within .02 dB), the times have:

| samples | through OptiX, ms, before | now | without the generator, before | now | PSNR, dB |
| --- | --- | --- | --- | --- | --- |
| 1 | 73.1 | **62.7** | 55.4 | 50.5 | 31.8 |
| 4 | 74.5 | **64.1** | 56.7 | 51.9 | 32.5 |
| 8 | 76.2 | **65.7** | 58.4 | 53.6 | 32.7 |
| 16 | 79.4 | **68.9** | 61.7 | 56.8 | 32.7 |

PSNR: with the generator. Of the 63 ms without OptiX 36 are the light of the lamp. What section 5 says of the scene stays true: path tracing with OptiX has 39.0 dB at 54.5 ms. The other scenes of ours are not concerned: what the renderer takes for moving there was listed after the warming up, and it is the five groups of the Dining Room and the ship, no pillar and no backdrop.

## 7. CoFLO by scene at 4 samples per pixel, 2027-01-01

The latest sealed measurements for the five common scenes, with the learned generator enabled, are collected here from [the frozen results CSV](../../evaluation/163/results.csv). The RTX 5080 frame time is the median on motion m1, including the Reconstructor where available. In Living Room 3 it is the corrected render median from amendment 8 plus the median OptiX pass. PSNR is averaged over 12 frames per sealed motion, two motions and eight seeds. The Dining Room is 512 × 512. The other scenes are 640 × 360. This table uses the existing runs from amendments 5, 6 and 8.

| Scene | Denoiser | Frame time (ms) | PSNR (dB) |
| --- | --- | --: | --: |
| Dining Room | Reconstructor | 14.89 | 39.04 |
| Spaceship | Reconstructor | 19.21 | 38.87 |
| Spaceship, pillars | Reconstructor | 24.38 | 38.25 |
| Spaceship, pillars, bright floor | Reconstructor | 24.24 | 37.12 |
| Living Room 3 | OptiX | 64.05 | 32.52 |
