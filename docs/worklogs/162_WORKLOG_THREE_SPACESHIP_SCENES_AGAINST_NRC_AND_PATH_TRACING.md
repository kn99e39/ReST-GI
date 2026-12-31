# WL162 — Three Spaceship scenes with more and more indirect light, against NRC and path tracing

Append-only record. The number is provisional, the owner classifies.

- Date: 2026-12-30, 17:27 (order) to 2026-12-31, 14:30. Machine: the local PC only for this record (RTX 5080 16 GB, driver 610.88, Windows 11); the generators were trained on LabServer69 (worklog 140E).
- Authority: the owner, 2026-12-30, on "원본, A4, A4 + 바닥 0.5의 세 장면으로 진행할까요?": "그래도 좋아. 다만, 그와 동시에 Spaceship 최적화도 진행해주라. 지금으로썬 NRC 기준치에 너무 못미쳐 성능이. 그리고 NRC에서도 저 Scene을 통해 새로운 Baseline을 선정해주라."; the aim: "특정 모델에 더 유리하게 하려는게 아니라 간접광 비율을 높임으로써 실제 차이가 얼마나 나는지를 보고 싶어서." On the size of the floor's patches, 2026-12-31: "일단 A로 두고" (5 m).
- **Development measurements.** No protocol was frozen and no verdict is given. The settings of NRC and of ours were chosen on this very motion. The measurements for figures and tables are made apart, on motions and a camera drawn for them (worklog 163).
- **What kind of progress this is:** a comparison. No code of `coflo/` is changed.
- Code: canonical, `27b14141` (161A and 158F in it). Generators: `results/coflo140e/trained/{original,pillars,floor}_many_1.pt` (sha256 1f04cd72, 271a514a, eaea453e; 1,500 placements each, never the frames of the comparison). Reconstructors: one a scene, made here.
- Evaluation: `evaluation/162/`. Scripts: `experiments/coflo162/` (raw data in `results/coflo162/three/` and `C:/Projects/NRC_Scenes/Scenes/runs/`, not tracked).

## 1. The scenes

Datasets `Spaceship` and `SpaceshipPillars`; the ship rises by up to 0.3 and turns by up to 30 degrees, everything else stands. Light scattered twice and more, of the light in the picture, found by path tracing before any other method was run: original 1.4 %, among 16 coloured pillars 12.2 %, the same with floor and backdrop of reflectance 0.5 17.9 %. Patches of ours: 4,516, 8,228 and 8,228.

## 2. Result

640 x 360, means of frames 0, 16 and 32 against 32,768 path-traced samples, shown image (sRGB, white at 1); ms: medians of 48 frames in motion, denoiser or Reconstructor included. NRC: of the two settings that were run with 64 samples the one with the higher PSNR, scene by scene (original: `--iterations 4 --threshold 0.01 --radiance 1`; the others: the same and `--feature 0.05`).

| | ms a frame | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- |
| **original** | | | | |
| NRC, 64 samples, OptiX | 18.5 | 38.82 | 0.00391 | 0.9881 |
| path tracing, 64 samples, OptiX | 20.7 | 40.77 | 0.00302 | 0.9921 |
| ours, no generator, 4 / 8 samples | 13.8 / 16.8 | 39.73 / 41.25 | 0.00310 / 0.00267 | 0.9908 / 0.9927 |
| ours, generator, 4 / 8 samples | 18.7 / 21.7 | 39.88 / 41.46 | 0.00306 / 0.00263 | 0.9910 / 0.9929 |
| **among pillars** | | | | |
| NRC, 64 samples, OptiX | 19.0 | 38.59 | 0.00469 | 0.9872 |
| path tracing, 64 samples, OptiX | 24.1 | 40.43 | 0.00367 | 0.9909 |
| ours, no generator, 4 / 6 / 8 samples | 17.2 / 18.9 / 20.4 | 38.29 / 38.98 / 39.34 | 0.00580 / 0.00556 / 0.00539 | 0.9894 / 0.9907 / 0.9915 |
| ours, generator, 4 / 8 samples | 23.6 / 26.6 | 39.14 / 40.45 | 0.00444 / 0.00401 | 0.9897 / 0.9918 |
| **among pillars, floor of 0.5** | | | | |
| NRC, 64 samples, OptiX | 19.0 | 38.63 | 0.00590 | 0.9877 |
| path tracing, 64 samples, OptiX | 24.5 | 40.23 | 0.00437 | 0.9896 |
| ours, no generator, 4 / 8 samples | 17.2 / 20.3 | 33.92 / 34.27 | 0.01497 / 0.01461 | 0.9876 / 0.9897 |
| ours, generator, 4 / 8 samples | 23.6 / 26.5 | 37.93 / 38.88 | 0.00667 / 0.00624 | 0.9891 / 0.9911 |

- **Original:** ours is ahead of NRC and of path tracing at equal time in all three measures (8 samples without the generator).
- **Among pillars:** no image of ours with the generator is as fast as NRC's; at 4.6 ms more it is ahead in all three measures. Without the generator, at NRC's time (6 samples), ours is ahead in PSNR and SSIM and behind in mean error. Path tracing at 24.1 ms is ahead of ours at 23.6 by 1.3 dB.
- **Floor of 0.5:** ours is behind. With the generator and 4 samples it takes 4.6 ms more than NRC and is behind it in PSNR and mean error, ahead in SSIM; path tracing at 24.5 ms is 2.3 dB ahead.

## 3. What the learned light brings

| 4 / 8 samples | original | among pillars | floor of 0.5 |
| --- | --- | --- | --- |
| PSNR with the generator, over none | +.15 / +.21 dB | +.85 / +1.11 dB | **+4.01 / +4.61 dB** |
| its time | 4.9 ms | 6.4 / 6.2 ms | 6.4 / 6.2 ms |

It grows with the indirect light, as the scenes were made to show. Three orders and more are missing without it: 0.4, 2.3 and 4.9 % of the light at frame 0 (worklog 158F).

## 4. Where ours loses

- **More samples do not help in the last scene:** 39.67 dB with 16, path tracing has 40.23 with 64 at less time. Without noise (256 samples, no Reconstructor) the state has 38.2, 38.5 and 37.6 dB there (worklog 140E). The largest errors lie under the ship, where the learned light is laid nearly evenly on floor patches of 5 m (`04_floor_frame_0.png`). Worklog 161B has what finer patches in the floor's middle would bring with every order composed: +1.2 dB at 4 samples, +2.5 at 16.
- **The fixed cost grows with the patches:** 3,712 more on the pillars take 3 to 3.4 ms without the generator and 4.9 with it (4 samples).

## 5. Limits

- One motion, one camera, three frames, one resolution. At 1920 x 1080 the original is ahead for path tracing (worklog 161B).
- Ours has two networks for each scene, trained on it (generator 11 to 27 minutes on an RTX 3090 after the light of 1,500 placements was traced, worklog 140E; Reconstructor 16 minutes here after 500 images of the renderer itself); NRC learns while it runs, OptiX's denoiser is one for all scenes.
- The time of the guides (albedo, normals) is not in the numbers of the OptiX denoiser.
- NRC's setting is not the same in all three scenes, see section 2; both settings are in the package.

## Added at 15:45: promised for these scenes and not done

- What chain surfaces and glass lose by holding the flux alone, and what links to them of four times the solid angle cost (`docs/heuristics.md` 3.15 and 3.14), is known for the original alone, where 1.4 % of the light is scattered twice and more. In the two pillar scenes it was to be measured and was not; it may be a part of what ours is behind there.
- The stripes of 1 to 2 % along the patch borders on the lower part of the pillars (worklog 158F): cause not found.

Both wait for the 5080, which belongs to the baseline runs (worklog 163).
