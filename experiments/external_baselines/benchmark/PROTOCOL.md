# Baselines on common scenes: protocol

Written 2026-12-31, before any run on a sealed condition. Owner's order of the same day: "일단 피어 세션들에게 양해를 구한 다음, 5080을 받아 베이스라인들을 싹 다 돌려보자고. 이건 실제로 figure 및 table에 들어갈 확률이 높으니 결과 오염 나지 않게 잘 해." Worklog 163 (number provisional). It measures the other methods; ours is run later on the same conditions by the same scripts. No threshold is set here and no verdict is given. Changes after the first sealed run are added at the end, with the reason, and never replace text.

## 1. Conditions

- **Scenes:** the Dining Room of the DNR release (512 x 512, five groups of things move); the Spaceship (640 x 360, the ship rises and turns), the same among 16 coloured pillars, and that with floor and backdrop of reflectance .5. The scenes' own materials, lights and pixel filter (tent).
- **Sealed:** two motions (`m1`, `m2`) and one camera (`c1`) for each family of scenes, drawn once by `conditions.py` from seed 20261231 under a rule of geometry alone; the first draw was valid for both cameras. Tables and figures take these. The three Spaceship scenes share motions and camera.
- **Development:** the motion and the camera on which every method of this project was tuned (`dev`, `own`). Settings are chosen there, earlier numbers are checked there, and it is shown only as such.
- How far things go is fixed by the scenes and not drawn: the ways of the DNR release in the Dining Room, a rise of .3 and a turn of up to 30 degrees in the ships. Both lie inside the placements that our own generators were trained on, which has to be said where ours is compared; moves beyond that range are not in this benchmark.
- 48 frames of motion after 192 frames of the same motion, in which caches and probes settle. Scored: every fourth frame, 12 in all.

## 2. Methods

| | program | settings |
| --- | --- | --- |
| Path tracing | DiningBench (D3D12), no cache, no Russian roulette | 1, 2, 4 .. 128 samples a pixel |
| NRC, SDK v0.15 | the same program with the cache; it learns in every frame, and that is in its time | 1 .. 128 samples; the cache's settings by rule 2.1 |
| DDGI, RTXGI 1.3.7 | the same program (TransGI reproduction, batch 69), Dining Room only; the light straight from the environment is path traced | 8 x 8 x 8 probes, 256 rays each; A: NVIDIA's settings, B: linear storage without thresholds; 1, 4, 16, 64, 150 direct samples |
| TransGI | our reproduction as it is called the baseline there (its batch 71: `transgi/baseline.py`, model `t015_leaky_seed0`, trained on the scene at rest), its real-time path, Dining Room only | one camera sample a pixel for the indirect light, 1, 4, 16, 64, 150 direct samples traced by Mitsuba in the same process. Mitsuba's film spreads each of them over the pixels under the tent filter, which leaves less noise a sample than drawing its place by the filter, as DiningBench does |
| TransGI, put together | its indirect light (image and time) and the direct light of the DDGI program (image and time); no such program exists, and the row is always called so | 1, 4, 16, 64, 150 direct samples |
| ReSTIR PT Enhanced, others | added by an amendment before their first sealed run | |

Path tracing and NRC count 7 scattering events in the Dining Room, as its reference, and 16 in the ships, whose reference has 64; what that loses was measured (`events`, 2,048 samples of one pose): .03 to .05 % of the light, against at most .02 % either way with 64 events. The Dining Room runs in the program that was made and checked for it (`NRC_DiningRoom`), the ships in its successor (`NRC_Scenes`); on the development motion both give the numbers of 2026-12-28 and 29 again (PSNR within .05 dB, times within .4 ms). DDGI and TransGI were run there in the same way (150 direct samples: A 32.6 dB, B 33.2 dB, 20.1 and 20.3 ms; TransGI with 64: 32.4 dB, 24.6 ms, its indirect light alone 6.9 ms). The drawn camera was checked against Mitsuba on the development motion: E of 2,048 samples .0006 to .0021, .02 to .09 when shifted by one pixel.

**2.1 Settings of NRC.** Eight are tried in every scene (those of 2026-12-29: iterations, threshold, radiance, feature size), on the development motion, 64 samples, two seeds. Taken is the one with the least E (section 4) of the raw image, one rule for all scenes. The Dining Room's program has the feature size fixed (.01), so six are tried there. Everything tried is kept. No setting of any method is changed after that.

Taken on 2026-12-31, before the first sealed run (`settings.json`; all values in `settings_table.json`): Dining Room `base` (4 iterations, threshold .01, radiance 1, feature .01; E .00946), Spaceship `t03` (threshold .03; .05535), pillars `f05` (feature .05; .02995), pillars and floor `f05` (.02065). The first few of every scene lie within the spread of the seeds: raw E at 64 samples is mostly noise, and the settings differ more in E_64.

## 3. Runs

- Fixed copies of programs and scenes, with hashes (`C:/Projects/Baseline_Benchmark`). RTX 5080, driver 610.88, Windows 11; the card also draws the desktop. Alone on the card: both other sessions have agreed to stay off it, every run goes through the shared lock, and the programs on the card are listed before and after each run. A run beside another one is not used.
- **Images** and **times** come from different runs. Images: seeds 1 to 3, at 16 and 64 samples 1 to 8. A seed is a whole trajectory, warming up included.
- **Times:** no image is written; all arms of a scene in turns, forwards and backwards, five times over. Wall clock from the edit of the scene to the idle device, 48 frames; median and 95th percentile over the frames of all five. Clocks, temperature and power are written down with every run.
- Reference: Mitsuba 3.5.1, path tracing, two independent halves of 16,384 samples for every scored frame (4,096 on the development motion). On the development motion it agrees with the references used until now (light within .03 %), and the benchmark's path tracer with it (within .04 %).
- Dr.Jit's AtomicReduceLocal is off wherever Dr.Jit runs: on this card it sums float32 wrongly.
- Denoiser: OptiX of the driver, one frame at a time, albedo and normals from Mitsuba (1,024 samples, without noise: better than any method has them in a frame), on every run of every method. Its time is measured by itself; the making of the guides is not counted, which favours the baselines.

## 4. Measures

`score.py`. **E:** squared error in linear light relative to the reference's energy, cut at its 99.9th percentile, the noise of the reference taken out by its two halves. **E_64, E_8:** the same of blocks. PSNR and mean absolute error (sRGB, white at 1), SSIM, median pixel, light. The error that stays without noise: from products of independent trajectories (seeds 1 to 8). Flicker: rms of x_t - (x_(t-1) + x_(t+1)) / 2 on the shown image over a film, over the pixels whose albedo and normal change by less than .02 in the three frames. Means over the 12 frames; the spread over seeds is given. Scenes are never averaged.

Scripts: `conditions.py` (draw), `reference.py`, `plan.py`, `bench.py`, `transgi_run.py`, `choose.py`, `denoise.py`, `score.py`, `summary.py`; the sealed part in one go: `main.sh`.

## 5. What it cannot say

One card, one program for path tracing, NRC and DDGI, another for each further method: a time is that of a program. TransGI's holds about 4 ms of Python and Dr.Jit overhead by its own measurement. NRC and DDGI are NVIDIA's libraries in a renderer of ours, not the renderers of their papers. Two motions and one camera a scene.

## Amendments

None.
