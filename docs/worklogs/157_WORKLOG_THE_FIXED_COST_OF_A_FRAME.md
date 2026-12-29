# WL157 — The fixed cost of a frame, and images of more than four samples

Append-only record. A new number, since it is about the whole frame and not about one step; the number is provisional, the owner classifies.

- Date: 2026-12-29, 16:00 to 17:42. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29, after section 6 of worklog 155A: "고정 비용 최적화를 진행해줘. 추가로 4번 항목인 8spp 이상을 막는 상한은 없애주면 좋겠어."
- **What kind of progress this is:** Runtime Optimization. **Global Factor Selective Reuse:** nothing changed; section 3 says what a selective recomposition of the state could save here.
- Code: canonical (`coflo/`), branch `wl156_fixed_cost`, measured commit `fdac5b8b`, before: `21d9bb5e`. It holds the merge of worklogs 140A and 140B (`a46ed494`), which changes no number here, and the rule of worklog 156. Options in all measurements: links between clusters, the sky from the points; the Reconstructor is on (the default).
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/157/`. Scripts: `experiments/coflo156/frames.py`; trials and raw data in `results/coflo156/` (not tracked).

## 1. Result

| ms a frame with the Reconstructor (medians of 80, five groups move, nothing awaited inside) | before (`21d9bb5e`, small=0.04) | after, small=0.04 | after, price=4e-5 |
| --- | --- | --- | --- |
| 1 sample a pixel | 18.4 | 17.6 | 16.1 |
| 2 samples a pixel | 18.9 | 18.2 | 16.7 |
| 4 samples a pixel | 19.9 | 19.1 | 17.5 |
| 8 samples a pixel | 27.2 | 21.1 | 19.6 |
| 16 samples a pixel | 45.4 | 24.8 | 23.1 |

## 2. What was done

- **Images of more than four samples** (`63aa4535`). A camera's records were read from the state by one launch up to 2^20 of them, four samples of 512 x 512 pixels; more went another way, by which the state was first written out by direction. All are read by launches now, however many. And what the Reconstructor is told of a pixel went with the square of its samples (35 ms for 32); the first four samples speak for a pixel, as in the images that its network learned from. The images
  are as good as before: 39.7, 39.9 and 40.0 dB at 8, 16 and 64 samples (frame 0).
- **The directions that are worth it** (worklog 156) make up most of the rest.
- **Four small steps** (`fdac5b8b`): the links between standing things lie receiver after receiver (0.54 -> 0.43 ms), one kernel makes the coefficients of the learned state in place of a product for each of 0.2 million small matrices, the tokens' products run on the tensor cores (they differ by 3e-4; whether factors hold is asked with a tolerance of 0.1), and a kernel call costs the host a quarter less. The read state differs by 4e-5 of itself.
- **The harness read the animation from its file at every frame**, 0.04 ms within every frame time since worklog 150. It reads it once now. So this much of the difference in section 1 is not the renderer's.

With 8 samples a frame now takes less than 20 ms, at 39.6 dB (mean of frames 0, 16 and 32) in place of the 39.1 of 4 samples.

## 3. What was measured and not built

- **To compose only what changes.** Section 6 of worklog 155A found that the light of 12 % of the patches changes by more than 1 % from a frame to the next, and that all of the state is composed again. If only that share of the patches sends anything in the two couplings, a frame takes 15.3 ms in place of 16.4; with 3 % 15.0, with none 14.9. So 1.0 ms is the most that can be had, before what it costs to know which patches changed. The 4 ms that had been told to the owner were an estimate from an
  older code. The couplings' time lies with the receivers and with the links, not with who sends.
- **The device waits for the host?** No: at the end of every step the host is 1.2 to 2.8 ms ahead. What was called standing still (about 2 ms) lies between the 650 pieces of a frame, 2 to 3 microseconds each.
- **The tokens on a stream of their own**, beside the light that they do not ask: 0.14 ms. Taken back.
- **Tensor cores for all products:** the couplings became slower.

## 4. What is left

By the device's clock at 1 sample (16.4 ms, before the last steps): the relation 3.1, the couplings 4.0, the generator 2.4, the source state 2.1, the image 1.9, the rest 2.9. Of the relation and the source state 2.4 ms are rays: 249 thousand links with a moving end alone ask sixteen rays each at every frame.

## Tests

64 files OK, none not (every test file of the package, on an exported copy of `fdac5b8b`).
