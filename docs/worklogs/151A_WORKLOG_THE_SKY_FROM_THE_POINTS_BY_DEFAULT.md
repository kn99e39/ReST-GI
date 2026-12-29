# WL151A — The sky from the points by default

Append-only record. A suffix of WL151, whose option becomes the default here; the number is provisional, the owner classifies.

- Date: 2026-12-29, about 18:35 to 19:11. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29, first "sky points는 이 Scene에만 통용되는거야? 아니면 다른 Scene들에서도 쓸 수 있는거야?" (section 2), then, told what the option does and that a default would have to switch itself off where it cannot be had: "뭐 일단 그럼 걘 합격. 쓰는거로 하자."
- **What kind of progress this is:** image quality at few samples, and Runtime Optimization. The selective update of the learned Global factors is not touched.
- Code: canonical (`coflo/`), branch `wl151a_sky_by_default`, measured commit `d0e11f3e`.
- Development measurements. No protocol was frozen and no verdict is given. The default is adopted by the owner's words above; nothing else is closed or adopted by this file.
- Evaluation: `evaluation/151A/`. Scripts: `experiments/coflo151a/`, `experiments/coflo155a/default.py`, `experiments/coflo154a/lr3.py`; raw data in `results/sky_scenes/` (not tracked).

## 1. Result

| Dining Room, 512 x 512, all five groups move, nothing asked of the renderer | before | now |
| --- | --- | --- |
| ms a frame with the Reconstructor, 1 sample a pixel | 44.9 | 40.8 |
| ms a frame with the Reconstructor, 2 samples a pixel | 45.3 | 41.6 |
| ms a frame with the Reconstructor, 4 samples a pixel | 45.9 | 42.9 |
| PSNR with the Reconstructor, sRGB, white at 1, dB, 1 sample a pixel | 33.39 | 36.14 |
| PSNR with the Reconstructor, sRGB, white at 1, dB, 2 samples a pixel | 35.55 | 37.92 |
| PSNR with the Reconstructor, sRGB, white at 1, dB, 4 samples a pixel | 36.98 | 38.99 |
| PSNR without the Reconstructor, dB, 1 sample a pixel | 17.60 | 25.69 |
| PSNR without the Reconstructor, dB, 2 samples a pixel | 21.34 | 28.99 |
| PSNR without the Reconstructor, dB, 4 samples a pixel | 23.80 | 31.49 |
| device memory of torch at most, GB | 5.1 | 5.5 |

"Before" is worklog 156A. The time falls because the light past the shapes that stand is kept, which comes only with the maps (worklogs 151, 152): with the maps alone (`sky=dict(passes=0)`) a frame of four samples takes 48.7 ms. An hour earlier the same setting, asked for by name, was timed at 41.8 ms (worklog 156A).

## 2. Other scenes

Until here the option had been measured in the Dining Room under one light. Without the Reconstructor (no other scene has a network), against 1,024 samples of the way before, on the code of worklog 156A:

| PSNR in dB (pixels visibly off, %: more than 16 of 255 as displayed) | 1 sample, before | 1 sample, now | 4 samples, before | 4 samples, now | 1,024 samples, now | light, % |
| --- | --- | --- | --- | --- | --- | --- |
| test room, a map with a sun | 9.9 (46.1) | 22.5 (21.8) | 21.4 (11.6) | 31.2 (2.3) | 47.7 (0.01) | 100.02 |
| test room, a sky of one colour | 14.0 (42.1) | 25.8 (5.8) | 18.0 (34.1) | 34.2 (1.9) | 47.1 (0.00) | 100.04 |
| development room, one colour and a lamp | 14.8 (60.5) | 29.4 (5.9) | 25.4 (15.2) | 39.5 (0.4) | 51.6 (0.00) | 99.99 |
| Dining Room, as it is | 17.7 (23.4) | 26.3 (4.2) | 24.1 (14.4) | 33.9 (1.2) | 44.2 (0.00) | 99.96 |
| Dining Room, light at 60 | 19.1 (19.6) | 30.5 (2.8) | 22.9 (17.4) | 36.6 (0.8) | 40.3 (0.01) | 99.94 |
| Dining Room, light at 140 | 20.7 (12.8) | 25.7 (2.5) | 24.1 (12.5) | 33.2 (1.1) | 43.7 (0.00) | 99.94 |
| Dining Room, light at 295 | 25.9 (2.9) | 29.6 (1.1) | 27.5 (3.1) | 36.1 (0.5) | 39.9 (0.00) | 100.03 |

- The rooms: that of `tests/test_coflo_scene_kernel.py` (1,136 patches; textures, plastics, conductors, a lamp and a picture that glows) under a map with a sun of 2 x 2 texels and under one colour, and the development room of worklog 140 (488 patches; a weak sky of one colour, a lamp on the ceiling). No generator. In the Dining Room the environment is turned, so that the sun stands elsewhere or shines past the window.
- Both ways lead to the same image. What is left between them at 1,024 samples is in part the noise of the way before.
- On conductors little is gained: they take the sky from the direction that is drawn from the material, by a ray.
- LR3 and BMW27 have one area light and no environment: nothing to gain, and nothing changes. LR3 on the measured commit: no pixel is further than 9e-07 of the image mean from worklog 156A's image, and an update takes 48.4 ms (49.3 there).
- The Spaceship has a sky of one colour, but its canopy is rough glass, which the scene for kernels does not know. So it is drawn as before. This was read in the code and not run.

## 3. What changed

- `FirstHitRenderer(sky="auto")` is the default: the maps where the scene has an environment, the kernels trace it and the source state comes from points; else the camera's light sample asks every emitter, as before, and `renderer.unmapped` says why.
- `sky=None` asks for the former way, `sky="points"` or a dict of settings refuses with the reason where it cannot be had.
- The scripts of worklogs 150 to 155A that name `small` get `sky=None` unless they ask for the maps (`experiments/coflo150/dining.py`). In `experiments/coflo156/frames.py` the arm `clusters` asks for `sky=None`, so that it stays what worklog 156A measured.
- The source state has another scatter where the maps are on (its mean is the same): one ray to the sun and one to the sky a point, and the light that stands gathered over 64 builds.

## 4. Limits

- Those of worklog 151, section 6. The sun is told from the sky by a thousandth of the sphere: an environment with a bright light wider than that has it in the sky, and the edges of its shadows are smoothed. Not measured.
- The first build of a scene gathers eight passes at once, and each of the next 56 one more: the source stage of these builds takes longer (worklog 151).

## Tests

64 of 64 test files pass on d0e11f3e (exported copy, four processes side by side, 2026-12-29 19:01:47 to 19:10:51), two tests of the default among them (tests/test_coflo_sky_map.py). The later commit of this record changes no code of the package.
