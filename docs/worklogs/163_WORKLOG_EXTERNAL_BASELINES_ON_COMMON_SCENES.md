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
