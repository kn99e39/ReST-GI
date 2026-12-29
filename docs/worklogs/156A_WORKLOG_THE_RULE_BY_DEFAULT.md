# WL156A — The rule by default

Append-only record. A suffix of WL156, whose option becomes the default here; the number is provisional, the owner classifies.

- Date: 2026-12-29, 17:50 to 18:23. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29: "small은 없애고 이번에 통합한 새 규칙을 기본값으로 설정해줘. 나머지는 같이 논의하자." So links between clusters and the sky from the points stay off by default until that talk.
- **What kind of progress this is:** Runtime Optimization. The selective update of the learned Global factors is not touched.
- Code: canonical (`coflo/`), branch `wl156a_rule_by_default`, measured commit `532bb2f2`.
- Development measurements. No protocol was frozen and no verdict is given. The default is adopted by the owner's words above; nothing else is closed or adopted by this file.
- Evaluation: `evaluation/156A/`. Scripts: `experiments/coflo155a/default.py`, `experiments/coflo156/frames.py`, `experiments/coflo154a/lr3.py`; raw data in `results/coflo156/by_default/` (not tracked).

## 1. Result

| Dining Room, 512 x 512, all five groups move, nothing asked of the renderer, with the Reconstructor | before: every direction | now |
| --- | --- | --- |
| ms a frame, 1 sample a pixel | 119.0 | 44.9 |
| ms a frame, 2 samples a pixel | 119.1 | 45.3 |
| ms a frame, 4 samples a pixel | 119.6 | 45.9 |
| PSNR, sRGB, white at 1, dB, 1 sample a pixel | 33.39 | 33.39 |
| PSNR, sRGB, white at 1, dB, 2 samples a pixel | 35.56 | 35.55 |
| PSNR, sRGB, white at 1, dB, 4 samples a pixel | 36.98 | 36.98 |
| device memory of torch at most, GB | 11.2 | 5.1 |

The times before are those of worklog 155A (`2723661f`), the PSNR before is that of the present code with every direction. The memory problem that worklog 155A found in these settings, 10 to 12 GB while a state is composed, is gone with the numbers.

A second scene, for the first time with the rule:

| LR3, 640 x 360, 7,052 patches: the light scattered twice (order n = 2, `clusters=True`, no generator), without noise, against 2,048 path-traced samples | every direction | by default |
| --- | --- | --- |
| relative L2 of blocks of 8 x 8 pixels, % | 7.54 | 7.61 |
| the same on the walls alone, % | 4.45 | 4.45 |
| light of the image, % | 100.86 | 100.86 |
| an update after the sofa has moved by a centimetre, ms | 58.1 | 49.3 |

In blocks of 8 x 8 pixels the default is 0.76 % of the image mean (rms) off the states with every direction, the hundredth largest block 3.5 %. `small=0.04`, with which worklog 154A drew this scene, was 1.91 and 9.9 % off them, its update took 43.8 ms (7.82 % off path tracing). So here the rule stays 2.5 times nearer to the full states than `small`, for 5 ms more; in the Dining Room the two were alike (worklog 156). The code of worklog 154A with every direction gives the same error and time as the present one (58.3 ms): nothing got slower since.

The two options that are left, each alone and both, on top of the default:

| Dining Room, on top of the default | the default | with `clusters=True` | with `sky="points"` | with both |
| --- | --- | --- | --- | --- |
| ms a frame with the Reconstructor, 1 sample a pixel | 44.9 | 21.0 | 40.4 | 16.1 |
| ms a frame with the Reconstructor, 4 samples a pixel | 45.9 | 22.0 | 41.8 | 17.5 |
| PSNR with the Reconstructor, dB, 1 sample a pixel | 33.39 | 33.42 | 36.14 | 36.22 |
| PSNR with the Reconstructor, dB, 4 samples a pixel | 36.98 | 37.11 | 38.99 | 39.13 |
| PSNR without the Reconstructor, dB, 1 sample a pixel | 17.60 | 17.59 | 25.69 | 25.71 |
| PSNR without the Reconstructor, dB, 4 samples a pixel | 23.80 | 23.81 | 31.49 | 31.54 |

(The column with both is that of worklog 157, commit `fdac5b8b`, where the rule was asked for by name.)

## 2. What changed

- `FirstHitRenderer(price=4e-5)` is the default (`coflo.transport.split_states.PRICE`). `price=None` gives states with every direction, for a comparison.
- `small` and `smallest_patches` are gone from the package. The scripts of worklogs 150 to 155A name `small`: with `small=None` they get states with every direction, as before, and with a number they stop and say that they belong to the commit of their worklog (`experiments/coflo150/dining.py`). The scripts that are still in use (152, 154A, 155A, 156) follow the default.
- It holds for every scene that the first-hit renderer draws on split states. `SplitResponse` by itself holds every direction unless it is told a price, so that the Playground, which composes its states by its own code, is as it was.

## 3. What this does not do

- The price was chosen on the Dining Room (worklog 156). On LR3 only the light scattered twice was looked at, without a generator; BMW27 and the Spaceship were not drawn.

## Tests

64 of 64 test files pass on 532bb2f2 (exported copy, four processes side by side, 2026-12-29 18:20). The later commit of this record changes one sentence of a description in the package and no code.
