# WL161A — Only what changed, and the steps of a build beside each other

Append-only record. A suffix of WL161; the number is provisional, the owner classifies.

- Date: 2026-12-30, 18:20 to 22:00. Machine: the local PC only (RTX 5080 16 GB, driver 610.88, Windows 11), environment `external/8dna26/.venv-cu128`.
- Authority: the owner, 2026-12-30, on the selective recomposition of worklog 161 (B): "아까 네가 효용만 잰 B 방식 있잖아. 그거 착수 부탁해. NRC에 닿지 못할 수도 있지만, 우리 방식은 State Build 고정비용이 가장 크기 때문에 sample당 품질 상승치가 높은 우리 방식은 화질을 높였을 때 이길 가능성이 있어."; then "비휴리스틱한 방법으로 최대한 잘 만들어봐."
- **What kind of progress this is:** **Runtime Optimization**, all that is kept of it. **Global Factor Selective Reuse:** its rule is unchanged (factors are made again where the token or the turn is beyond the tolerance of WL149). Two ways to reuse more were built, are exact or bounded, and lost time: sections 3 and 4.
- **No heuristic is added, and none is taken out.** Nothing is passed over by a threshold; every light is that of the present poses.
- Code: canonical (`coflo/`), branch `wl161a_only_what_changed` from `66f49087`: `689e608b`, `6a702c16`, merged with Canonical_CoFLO `40042147` in `66e21c6d`, `def1a9d5`. Not merged into Canonical_CoFLO.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed by this file.
- Evaluation: `evaluation/161A/`. Scripts: `experiments/coflo161a/`, as they were run from `results/coflo161a/` (raw data there, not tracked).

## 1. Result

The Spaceship in motion, 640 x 360, as worklog 158E measured it: means of frames 0, 16 and 32 against 32,768 path-traced samples, as shown (sRGB, white at 1); medians of 48 frames. "Before" is `66f49087` (worklog 158E).

| | ms a frame, before | ms a frame, now | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- | --- |
| path tracing, 64 samples, OptiX denoiser | 20.7 | | 40.77 | 0.00302 | 0.9921 |
| NRC, 64 samples, OptiX denoiser | 18.5 | | 38.82 | 0.00391 | 0.9881 |
| **ours, 4 samples, with the generator** | 21.4 | **18.4** | 39.82 | 0.00310 | 0.9909 |
| ours, 8 samples, with the generator | 24.2 | 21.6 | 41.40 | 0.00265 | 0.9930 |
| **ours, 4 samples, no generator** | 16.2 | **13.5** | 39.63 | 0.00313 | 0.9907 |
| ours, 8 samples, no generator | 19.1 | 16.5 | 41.17 | 0.00268 | 0.9928 |
| ours, 1 sample, no generator / with it | 14.4 / 19.3 | 11.8 / 17.6 | 33.10 / 33.17 | 0.00632 / 0.00630 | 0.9674 / 0.9676 |

The three measures are those of worklog 158E to the last digit given. In the time of NRC with 64 samples ours now has 4 samples with the generator, or 8 to 11 without it.

The Dining Room by default, 512 x 512, five groups moving; medians of 80 frames, before and now one after the other (`times_view.py`):

| ms a frame | before | now |
| --- | --- | --- |
| 1 sample | 14.64 | 13.75 |
| **4 samples** | 16.19 | **14.43** |
| 8 samples | 18.44 | 16.62 |

These are frames of a renderer that is told the camera's samples before the state is built (`update(view=)`). The protocol of worklog 154B does not tell it: 15.56 ms at 4 samples (15.95 in worklog 158E). Image at 4 samples: 39.62 dB, mean error 0.00567, SSIM 0.9820, that of worklog 141B, whose partition and weights are in this code and not in "before" (that session: the same time with both). NRC with 64 samples: 39.14 dB, 0.00610, 0.9836 at 22.1 ms, so ours stays behind in SSIM.

## 2. What a frame shares with the one before

Shares of the senders whose light is another one than at the frame before, bit by bit, and of what they reach (`same.py`):

| | patches | entries close by | standing links between clusters |
| --- | --- | --- | --- |
| Dining Room, first coupling, to the bit | .093 | .083 | .139 |
| Dining Room, second coupling, to the bit | .925 | | |
| .. by more than a provable limit | .165 | .149 | .227 |
| Spaceship, first coupling, to the bit | .094 | .184 | .135 |
| Spaceship, second coupling, by more than the limit | .287 | .419 | .497 |

The limit has no hand-set value: a change of a patch's radiance that is too small to move the shown image by half a step of its 8 bits, 1 / (510 x 12.92) = 1.52e-4 of the white of the display. The second coupling carries the learned Global light, whose latent joins every patch with every other, so to the bit nearly all of it is new at every frame.

## 3. B as kept differences: built, slower, dropped

`dropped/kept_light.py`: the light that every cluster shows is kept; a patch sends its difference from what it sent last, only where that is beyond the limit; clusters and links take differences up. The image holds the limit. The Dining Room at 4 samples took **15.95 and 16.04 ms with it, 15.61 and 15.55 without**. Finding the differences by texel took .26 ms, taking them up by the clusters .54 where the whole sum takes .14, the links .18 in place of .39. The whole sums are read in order from small tables; the differences are scattered. That is why worklog 158E's bound for B (1.4 and .6 ms, launches with fewer lanes and nothing for the search) could not be reached.

## 4. Learned factors only where light arrives: built, slower, dropped

Of the patches whose factors are made again at a frame (204 in the Dining Room, 638 to 703 in the Spaceship) 35 and 49 % get no light, and of their direction bins 84 and 80 % have none. The factor c of such a bin is multiplied by zero. `dropped/lit_bins_and_tokens_beside.patch` makes c for a bin when it first has light, from the token of the making: the same numbers. But c is the small part of the making (.06 to .09 ms of .66 and 1.48), a, which every patch needs, the large one; to list the bins cost more: the generator's steps took .2 ms more in both scenes, the frames .6 (Dining Room) and 1.6 ms (Spaceship) more than without it.

## 5. What is kept

**The steps beside each other.** A build is some 200 launches, many of them small, and the device stood idle for the host or for lanes that a small launch does not have. The camera's rays ask no state; the relation, the light through glass and metal (chains) and the source state ask the poses and nothing of each other; the generator's factors do not need the first response and the first flight, nor these them. Each has a stream of the device now, and the composition waits for each where it needs it (`docs/Architecture.md`, order of the steps). In turns within a run, 4 samples (a column holds the runs that had it; 19.32 and 19.62 are of one run):

| ms a frame, medians of 96 | one line | camera beside | .. and the generator | .. and chains and source |
| --- | --- | --- | --- | --- |
| Dining Room | 15.53, 15.57 | 15.21, 15.22 | 14.59 | **14.26** |
| Spaceship with its generator | 20.43, 20.63 | 19.23, 19.27, 19.62 | 19.32 | **18.36** |

Images of one line and of steps beside each other differ as two runs of one line do (rms 9e-4 in the Dining Room, 3 to 5e-5 in the Spaceship).

The gain comes with the camera. Without a view the relation, chains and source state take as long beside each other as one after the other (Dining Room 16.30 and 16.22 ms) or longer (Spaceship 21.78 and 22.46), so these stay in one line there. So do renderers that ask Mitsuba's scene or a medium that is not compiled: launches of Dr.Jit stand in order with torch's default stream alone.

**Less of the host before the first launch.** Poses go to the carrier, the scene and the charts as arrays: 1.33 -> .85 ms (Spaceship, 87 shapes), .69 -> .56 (Dining Room). The camera is sent off while the host waits for the covered points (.33 ms).

**What stands or has no direction is not done again.** Patches that send the same in every direction are no lanes of the far links' senders (their mean is read where it lies); where the segments of standing links end is found once; rays that something may be in the way of are looked for on the patches near it alone.

## 6. Two faults on the way

- 20:14:09: a second round of launches read counts that belonged to the first (`cluster_relation.py`, in development): an illegal access, driver events 13 and 153. Repaired before anything was committed.
- 20:43:35: in a first trial of two streams the composition did not wait for the relation: an illegal access in the Spaceship. The Dining Room's 14.92 ms of that trial is void. The order of the streams was then written down step by step (`first_hit.py`, `_Lines`), with one more line for the camera: memory that one stream drops may be used anew by the stream that made it while another still reads it.

Nobody else had the device at either time.

## 7. Limits

- The gain hangs on how the driver lets streams share the device; it is measured on one card and one system.
- The times of single stages overlap now: their sum is more than the frame (`Stages`).
- A renderer reserves more of the device's memory, a pool for each stream: 5.9 to 6.3 GB in runs that used both ways; allocated at most 4.40 GB in the Dining Room (before 4.03).
- What is left of the host's time before the first launch (.6 to .9 ms) and the launches of the generator's networks were not worked on further.

## Tests

66 of 66 test files OK (`def1a9d5`, on an exported copy, 22:00; `66e21c6d` before it as well). New: factors that are asked ahead and made in a stream of their own are the same, over six edits. That the image of `update(view=)` is the one that `image()` makes by itself, to the bit, was tested before and holds with the steps beside each other (`test_coflo_sky_map`).
