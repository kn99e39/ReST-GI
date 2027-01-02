# WL161B — What finer light where it is needed could bring (an estimate), and the Spaceship at Full HD

Append-only record. A suffix of WL161 (what a method could bring before it is built); the number is provisional, the owner classifies.

- Date: 2026-12-31, 08:50 to 09:35. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`.
- Authority: the owner, 2026-12-31, on the choice between floors of 5 and 2.5 m: "2.5m, 5m도 사람이 정한 값이잖니", then "일단 A로 두고, C의 효용성을 예상해봐. 실제로 구현은 아직 하지 말고". A: the present sizes stay. C: the patches stay as they are, and at every build the light is held more finely only where the shown image needs it, by a bound on the error. And: "Full HD에서 현재 모델로 비교했을 때 path tracing이나 nrc랑 비교했을 땐 어때?"
- **Measurement only.** Nothing of `coflo/` is changed, C is not built, no criterion was set. Code: canonical, `27b14141`.
- Evaluation: `evaluation/161B/`. Scripts: `experiments/coflo161b/` (raw data in `results/coflo162/` and `C:/Projects/NRC_Scenes/Scenes/runs/fhd_*`, not tracked).

## 1. How C was estimated

By trials that already know where finer patches help. In the Spaceship scenes the floor is cut in two meshes, the middle 12.2 m, where ship and pillars stand, and the rest; the middle has patches of its own size. In the Dining Room the surfaces were ranked by what halved patches take off the error of the picture. Every order of the light is composed (16), so that no generator is in the comparison; shown images go through the Reconstructor of the Spaceship or of the Dining Room. **An upper bound:** C would have to find these places by itself, at every build, and the time for that is not in the numbers.

## 2. The image

PSNR of frame 0, shown image, dB, at 4 / 8 / 16 samples; ms: a frame in motion at 4 samples, no generator, with the Reconstructor, after the light past the standing shapes is gathered:

| | present patches | ms | finer where it helps | ms |
| --- | --- | --- | --- | --- |
| pillars, floor of 0.5 (middle in 1.22 m) | 35.69 / 37.04 / 37.83 | 17.7 | **36.91 / 38.95 / 40.35** | 18.3 |
| pillars (the same) | 38.07 / 39.75 / 40.86 | 17.5 | 38.42 / 40.31 / 41.63 | 18.3 |
| original Spaceship (the same) | 39.84 | 13.9 (one floor) | 39.87 | not measured warm |
| Dining Room (26 of 53 surfaces, half as wide) | 38.48 | 11.0 to 11.2 | **39.59** | 14.1 |

- The floor of 0.5 in steps, 4 samples: 5 m 35.69 dB, 2.44 m 36.39 (17.7 ms), 1.22 m 36.90 (18.3), 0.61 m 36.98 (19.9). From 1.2 m on other errors are the larger ones: the near floor makes 13 % of the squared error, 30 % with 5 m.
- Without noise the middle alone in 2.44 m (32 patches more) has the 38.63 dB that the whole floor in 2.5 m has (2,370 more).
- Dining Room: all patches x 0.7: 39.45 dB, 13.7 ms; x 0.5: 39.70 dB, 17.6 ms. The 26 surfaces make 80 % of the gain with 1,890 of the 8,119 patches; most of them move, so their links are made again at every frame, and they cost 1.5 us a patch where all patches cost .8.

## 3. What a bound would ask for

The light on the floor's middle as the trial with 0.61 m found it, cut in halves as long as what 5 x 5 nodes can hold is off by more than half a step of 8 bits in the shown image (`leaves.py`): 835 cells, from 1.52 to 0.19 m; 526 with one step, 388 with two. The noise and the patch borders of that trial are in the count, so it is rather high. Patches of 1.22 m are 100 for the same area and give nine tenths of the gain: a strict bound asks for more than the measures reward.

## 4. Correction

The times of floors of 5 and 2.5 m that were told on 2026-12-30 and stand in worklog 158F (16.8 / 19.7, 23.9 / 28.0 and 24.0 / 28.1 ms) were taken while the light past the standing shapes was still being gathered (the first 56 builds of a renderer). After that, with the Reconstructor and the code of today: original 13.9 / 14.8, pillars 17.3 / 19.1, floor of 0.5 17.5 / 19.1 ms. The whole floor in 2.5 m costs .9 to 1.8 ms, not 3 to 4.

## 5. The Spaceship at 1920 x 1080

In motion, means of frames 0, 16 and 32 against 8,192 path-traced samples, shown image; medians of 48 frames; OptiX's denoiser 6.4 ms:

| | ms a frame | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- |
| path tracing + OptiX, 4 / 8 / 16 samples | 13.3 / 19.7 / 32.3 | 37.91 / 39.77 / **41.50** | 0.00475 / 0.00387 / 0.00320 | 0.9863 / 0.9892 / 0.9913 |
| NRC + OptiX, 4 / 8 / 16 samples | 14.2 / 20.7 / 34.1 | 36.34 / 37.76 / 39.13 | 0.00536 / 0.00456 / 0.00391 | 0.9839 / 0.9867 / 0.9888 |
| ours, no generator, 1 / 2 / 4 samples | 22.9 / 29.5 / 44.4 | 35.52 / 39.55 / 41.16 | 0.00479 / 0.00324 / 0.00274 | 0.9737 / 0.9882 / 0.9910 |
| ours, generator, 1 / 2 / 4 samples | 27.8 / 33.8 / 47.2 | 35.63 / 39.77 / 41.46 | 0.00476 / 0.00320 / 0.00270 | 0.9740 / 0.9884 / 0.9911 |

At about 33 ms ours (2 samples) is ahead of NRC (16) in PSNR and mean error and just behind in SSIM; path tracing (16) is ahead of both in PSNR and SSIM and level with ours in mean error. Below 23 ms there is no image of ours. A sample a pixel costs ours 7 ms, path tracing 1.6: at 640 x 360 the fixed cost of the state hid that.

Not equal conditions: the Reconstructor was trained at 640 x 360, NRC's settings were chosen there; the guides of OptiX (albedo, normals) are not in its time. In this scene 1.4 % of the light is scattered twice and more. The Dining Room and the scenes among pillars were not measured at this size.

## 6. Reading (own assessment, not a verdict)

- C is worth something where much of the light is indirect and things stand on or beside large surfaces: about 1.1 dB at 4 samples in two scenes of four, more with more samples (2.5 dB at 16), .4 in the third, nothing in the original Spaceship.
- Its price is the finer places (.6 to 3 ms here) and the search for them, which nobody has measured.
- Two things are open before anything is built: whether the error can be bounded from above at a usable cost, and how the learned Global light, which knows whole patches, gets onto the finer places.

## Addendum, 2027-01-02: section 5 on the partition in force

The runs of ours in section 5 were made with `experiments/coflo158/ship.py`, which reads a carrier from before worklog 141B (4,551 patches, borders along mesh edges) and a Reconstructor trained on it. That partition had been given up the evening before. The same script on the carrier, weights and Reconstructor in force (4,516 patches, `Three("original")` of worklog 162; `experiments/coflo161b/in_force.py`), RTX 5080, code of `1622738e`:

| | ms a frame | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- |
| ours, no generator, 1 / 2 / 4 samples | 21.6 / 28.8 / 43.6 | 35.69 / 39.54 / 41.19 | 0.00465 / 0.00322 / 0.00273 | 0.9751 / 0.9883 / 0.9911 |
| ours, generator, 1 / 2 / 4 samples | 26.5 / 32.7 / 46.2 | 35.77 / 39.73 / 41.48 | 0.00462 / 0.00317 / 0.00268 | 0.9751 / 0.9884 / 0.9912 |

These rows take the place of the two of section 5; those of path tracing and NRC know no patches and stay. What section 5 says of them holds. A sample a pixel more costs 7.3 ms without the generator and 6.6 with it.
