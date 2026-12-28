# WL152 — A frame of the moving Dining Room under twenty milliseconds

Append-only record. A new number, since it changes how a state build is carried out from its start to the image; the number is provisional, the owner classifies.

- Date: 2026-12-28, 18:45 to 22:50. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner's target for the whole frame, first 20 ms (2026-12-27, "적어도 20ms까진 확보해줘"), then on 2026-12-28 at 20:33 "Bar를 더 높여야겠다. 4spp에서 20ms 달성을 목표로 바꾼다." The frame is the edit, the state build and the image.
- **What kind of progress this is:** Runtime Optimization. The selective update of the learned Global factors is what it was: the same rule, the same tolerance.
- Code: canonical (`coflo/`), branch `wl152_source_and_chains`, measured commit `1dd2ae47` against `b3a21e2e`. It uses the options `clusters=True` and `sky="points"`, and for the target `small=0.04`: all three off by default, the owner decides on them. The training, the generator with position octaves and the Dr.Jit camera are the ten uncommitted files of worklog 140A, used as a
  copy, unchanged. The generator is that of WL150, not trained again.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/152/`. Scripts: `experiments/coflo152/`; trials and raw data in `results/coflo152/` (not tracked).

## 1. Result

| ms a frame, all five groups move, nothing awaited inside (medians of 80 frames) | smallest patches flat: before | after | as it is: before | after |
| --- | --- | --- | --- | --- |
| whole frame, 4 samples a pixel | 45.2 | 19.3 | 86.7 | 60.1 |
| whole frame, 1 sample a pixel | 40.8 | 17.9 | 83.2 | 58.8 |
| 4 samples: fastest and slowest tenth | 43.4 to 48.7 | 19.1 to 19.5 | 86.0 to 88.6 | 59.7 to 60.6 |
| 4 samples: the slowest frame of 80 | 50.6 | 19.8 | 91.2 | 66.0 |
| device memory of torch at most, GB | 4.2 | 4.8 | 9.9 | 11.2 |

The target of 20 ms at 4 samples a pixel is met with the smallest patches flat: 19.3 ms in place of 45.2. Without that economy the frame takes 60.1 ms: not met.

| ms a frame, 4 samples (medians of 40 frames, each stage awaited) | smallest patches flat: before | after | as it is: before | after |
| --- | --- | --- | --- | --- |
| whole frame | 45.8 | 19.7 | 87.4 | 60.6 |
| moving the meshes | 1.1 | 0.3 | 1.1 | 0.4 |
| relation brought to the new poses | 5.9 | 3.1 | 6.0 | 3.2 |
| light from the sources | 9.0 | 2.0 | 21.1 | 8.5 |
| chains | 6.5 | 0.6 | 6.6 | 0.6 |
| coupling | 6.7 | 4.3 | 20.8 | 12.7 |
| responses | 3.6 | 1.5 | 11.9 | 17.2 |
| generator | 3.3 | 3.2 | 8.4 | 11.0 |
| form factors and inputs of the generator | 0.9 | 0.5 | 0.9 | 0.5 |
| joins of the read state | 1.1 | 1.0 | 3.0 | 2.9 |
| camera pass and state read | 7.5 | 3.3 | 7.6 | 3.5 |

| %, without noise, frames 0, 16, 32 against 8,192 path-traced samples, the scene's pixel filter | smallest patches flat: before | after | as it is: before | after |
| --- | --- | --- | --- | --- |
| median pixel, of the image mean | 0.92 | 0.92 | 0.92 | 0.91 |
| relative L2 of 8 x 8 blocks | 5.51 | 5.48 | 5.52 | 5.48 |
| relative L2 of the pixels | 11.92 | 11.89 | 11.94 | 11.91 |
| light | 99.79 | 99.79 | 99.80 | 99.80 |

| images of a frame as they are (box filter), against the same reference | smallest patches flat: before | after | as it is: before | after |
| --- | --- | --- | --- | --- |
| 4 samples: median pixel, % of the image mean | 1.19 | 1.19 | 1.19 | 1.19 |
| 4 samples: PSNR, gamma 2.2, white at the 97th percentile, dB | 29.9 | 29.9 | 29.9 | 29.9 |
| 4 samples: PSNR, sRGB, white at 1, dB (one image a frame) | 31.5 | 31.5 | 31.5 | 31.5 |
| 1 sample: median pixel, % of the image mean | 1.46 | 1.46 | 1.45 | 1.45 |
| 1 sample: PSNR, gamma 2.2, white at the 97th percentile, dB | 24.2 | 24.2 | 24.2 | 24.2 |
| 1 sample: PSNR, sRGB, white at 1, dB (one image a frame) | 25.7 | 25.7 | 25.7 | 25.7 |

The images without noise before and after differ by 0.003 % of the image mean (median pixel), 0.45 % relative L2; as it is, by 0.003 and 0.45 %.

## 2. What was done

What stands is kept, and a build asks what the moving shapes change of it. The division between shapes that stand and shapes that move is that of WL151 and WL154.

1. **Light from the sources** (`coflo.transport.kept_rays`). Of 6.1 M rays 1.26 M bring light past the shapes that stand. They are kept as segments; a build asks those that meet the box of a moving shape (some 230 thousand), and takes away what is stopped (some 45 thousand).
2. **Chains** (`coflo.transport.standing_chains`). 1.85 M segments of the light's paths between standing shapes are kept; 14 to 68 thousand of 4.19 M start points are walked again. The arrivals are bit-equal to a walk of all start points (tests).
3. **The answer to the light that stands** (`coflo.transport.split_states.Stood`) is kept; the patches on which this build differs from it answer the difference.
4. **A build waits for nothing.** A launch is as wide as the last build needed and an eighth more; what it found is written to the host's memory by a kernel, and checked once at the end. If the lanes did not do, the build is made again (0 of 89 frames).
5. **The order.** The links and rays of the relation ask the poses alone, so they are sent before the host prepares the chains, the source state and the covered parts. A delay of the host of 0.3 ms behind them does not lengthen the frame.

What cost more than it should:

6. **Addresses in double precision.** The place of a camera hit on its patch was found with some 650 double operations, which this card does at a sixty-fourth of the single rate: 1.5 of the 2.7 ms of the camera's launch at 4 samples. `coflo.geometry.hit_address` holds the same tables for hits that name their triangle and the weights in it, in single precision. Of 1,002,549 camera hits two come out on another patch; u and
   v differ by 1.1e-4 at most.
7. **Light by direction in between.** The rays on the 64 moving lobed patches went by way of a state of 1.8 MB a patch, of which a thirtieth was lit. They now go to the numbers directly, sorted by patch and spatial cell (`lobes.cu`, `bring_many`).
8. **States written to be read again.** The light that a coupling brings to a lobed patch lies on its nodes by the share of each. It is written once, together with the learned state, or as the read state (`split_states.Later`).
9. The form factors of standing links are kept; the generator skips direction bins without light.

## 3. What went wrong on the way

- For some hours a composition without a generator lost light when a launch of the chains had too few lanes: nobody asked whether they had done. Found by a test that had not been run before the commit; the renderer now always asks.
- With all patches as their responses say (no `small`) a state takes 1.6 GB in place of 0.14, and what this batch keeps of the light that stands did not fit on the device: the build stopped for lack of memory. It was found by the last measurement, not before, since every step had been tried with `small=0.04` alone. States of more than half a gigabyte are not kept now; the
  former ways do their part and give the same light (tests).
- For some commits (4e512d98 to bdf4140c) the camera asked the sun by four rays a pixel in place of four a sample. That was judged by the median pixel (0.81 against 0.77 %) and by images of one sample, where nothing changes. Against path tracing an image of four samples had lost 1.4 dB. It was found by the comparison of before and after, and taken back: 0.8 ms a frame, and the frame
  times of 18.5 ms at 4 samples that were given to the owner in between belong to those commits. To choose one of four directions by its light and to ask that one alone is worse yet (27.8 dB against 28.5 and 30.0; `results/coflo152/suns.log`, `resampled_sun.patch`): what is noisy is whether the sun is hidden.
- The first timing of the chains' change was made with an image that lacked their light at the camera; a test found it, and the number was corrected (32.8 to 32.4 ms).
- A kernel of our own for the products of the spatial weights was tried and is no faster than torch's (`results/coflo152/trial/`).

## 4. What this does not do

- The images are those of four even samples, without a denoiser. The 38 to 39 dB that were named for 4 samples on the same day are of a trial of another session (`results/state_numbers/`): samples given to noisy pixels, a denoiser, the filter of the reference, the walls mended. None of these is in the canonical code; what they would add to this frame time is not measured on this card.
- It speeds up a room in which most shapes stand. A shape that moves for the first time still leaves what stands, and the kept part is made anew once.
- Without `small` the couplings, the responses and the generator take 41 ms in all, before as after; what they no longer write in one stage they write in another. The gain there lies in the light from the sources, the chains, the relation and the camera.
- With the default settings (none of the three options) a frame at 1 sample takes 127 ms, 57 with `small=0.04`, of which 11 and 7 go into moving Mitsuba's scene along, which the harness of WL150 does.
- Left, measured but not built: the camera reads 1,990 of the 4,055 patches, while the second coupling, the read response and the joins are made for all; and 3,269 of 3,575 flat patches hold weights of their own only because these are estimated by samples.

## Tests

56 files OK, none not (every test file of the package, on an exported copy of the measured commit). In an earlier run, on abb4dd88, `tests.test_coflo_transport_b1` missed a limit: its Lambert check draws samples without a seed and allows a deviation of 3 %, and it came out at 3.3 %. Repeated 400 times the same check is above the limit 18 times on this branch and 15 times on the commit before the batch (`results/coflo152/lambert_chance.py`); the code under it was not changed.
