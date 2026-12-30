# WL161 — What a selective recomposition of the state could save in a frame

Append-only record. The number is provisional, the owner classifies.

- Date: 2026-12-30, 15:25 to 15:50. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`.
- Authority: the owner, 2026-12-30: "더 무서운 Baseline을 찾아버렸어. ReSTIR PT Enhanced가 Full HD에서 12ms 수준 frametime을 달성했다더라. 구조 변경을 감수하고서라도 성능을 더 확보해야 할 듯 해."; then, to three options, "A는 허용하지 않아. B는 그 효용성을 확인해보는 것으로 하자." A: the state spread over several frames, its light some frames late. B: only the light that an edit changes is made anew.
- **Measurement only.** Nothing of `coflo/` is changed, no criterion was set, the outcome is MEASURED. A bound on a saving is not a saving.
- Code: canonical, commit `07a6f0b2`. Scripts: `experiments/coflo161/` (`bound.py`, `tolerance.py`); raw data in `results/coflo161/` and `results/spaceship/c158/fhd_*.json` (not tracked).
- Before it: worklog 149B (shares and bounds in four small rooms, 2026-12-26) and worklog 157, section 3 (Dining Room: fewer senders in the two couplings, 1.0 ms at most).

## 1. The baseline, as its paper has it

Lin, Kettunen and Wyman, *ReSTIR PT Enhanced*, Proc. ACM Comput. Graph. Interact. Tech. 9(1), 13, May 2026, read from the PDF. RTX 5880 Ada, 1920 x 1080, one path a pixel, reuse over neighbours and over frames. 12.6 ms in its Spaceship (a night environment map, a glossy floor and a closer camera: not the scene of worklog 158), 14.5, 21.4 and 16.4 in three others, 9.89 to 20.70 (mean 15.53) in the four of its time table; 2.70 to 6.66 at 960 x 540. The table has no entry for a denoiser and the pictures are noisy. Another card than ours: times cannot be set side by side to the millisecond.

## 2. Ours at that number of pixels, one sample

| ms (medians of 28 frames in motion) | frame without the Reconstructor | with it | state alone | image alone, without / with |
| --- | --- | --- | --- | --- |
| Dining Room, 1440 x 1440 | 20.8 | 25.7 | 12.9 | 6.1 / 11.1 |
| Spaceship, 1920 x 1080, no generator, one direction | 26.2 | 31.2 | 14.2 | 11.2 / 16.3 |

Images of this size were timed, not judged: the networks were trained at 512 x 512 and 640 x 360.

## 3. The floor

The frame at 4 samples with the Reconstructor, and the same when the state is not composed at all: the edit, the light of the sources, the chains, the links and the image are made as always, and the state of an earlier frame is read (the image is wrong, the time is what is asked). No selective recomposition can be faster: it would have to know, at no cost, that nothing has changed.

| | whole frame, ms | floor, ms | saved at most, ms | patches whose light changes by more than 1 % from frame to frame | links made again |
| --- | --- | --- | --- | --- | --- |
| Dining Room, five groups move | 18.3 | 10.1 | 8.2 | 12.6 % | 325 of 1,602 thousand |
| Dining Room, one lamp | 17.6 | 9.8 | 7.8 | 3.3 % | not read |
| Spaceship with its generator | 37.5 | 21.1 | 16.4 | 13.0 % | 366 of 639 thousand |
| Spaceship without a generator | 23.9 | 19.2 | 4.7 | 12.9 % | - |

The steps that are left out (coupling, generator, responses, joins, the generator's geometry) sum to 8.4, 7.7, 16.0 and 4.7 ms when each is awaited, which agrees.

c and a of the learned factors made again: median 214 of 4,055 patches (mean 206) with five groups, 83 (76) with one lamp; Spaceship median 182 of 4,551, mean 780.

## 4. What it would do to the image

A patch sends anew only when its light has moved by more than t from what it sent last. The change is read off the full composition, so no rule could choose better.

| | t | send anew, first / second coupling | image against the full composition, frames 16, 32, 47 |
| --- | --- | --- | --- |
| Dining Room | 0.3 % | 15.8 / 31.1 % | 95, 98, 97 dB |
| | 1 % | 12.4 / 12.4 % | 88, 90, 89 dB |
| | 3 % | 10.5 / 7.7 % | 82, 82, 85 dB |
| Spaceship with its generator | 0.3 % | 22.1 / 77.2 % | above 105 dB |
| | 1 % | 20.8 / 61.3 % | 107, 100, 105 dB |
| | 3 % | 17.0 / 34.8 % | 91, 99, 99 dB |

Nothing adds up over 47 frames. The image is no obstacle.

## 5. What the present kernels make of it

Nothing: when 50, 25, 12 or 3 % of the patches send and receive in the two couplings, the Dining Room's frame takes 19.5, 19.0, 18.8 and 18.5 ms in place of 18.3. A selective recomposition needs couplings, a learned state and responses of its own that work through lists, and the states of the frame before beside the new ones.

## 6. Reading (own assessment, not a verdict)

- If the work falls to the share of links and senders that are new (about 30 % in the Dining Room, 60 to 70 in the Spaceship), of the 8.2 ms some 5 to 6 are left before what the search costs, of the Spaceship's 16.4 some 5, of its 4.7 without a generator some 2. Estimates.
- At two million pixels that takes the Dining Room from 25.7 ms to about 20, the Spaceship without a generator from 31.2 to about 29. The image alone takes 11 and 16 ms there. So this kind of reuse alone does not reach the baseline's times, however well it is built.
- Not measured: a scene in which most stands still but the state is large; several unlike edits in a row; the memory of the kept states.

## Addendum: a limit met on the way

An image of 64 samples at 640 x 360 with two directions does not fit the 12 GB that a run on this PC may take, beside the Spaceship's state with its generator: the light samples of all launches are kept until the device has been waited for. It was drawn as four images of 16.
