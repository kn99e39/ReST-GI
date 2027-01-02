# WL170 — A budget of floats finds the price, but the peak memory does not follow the floats across scenes

Append-only record. A new number: item B2 of the owner's directive (`evaluation/164/sources/00_directive.txt`), worklog 164 section 4.3 and its diagnosis "floats against memory across scenes" (section 10). The owner classifies.

- Date: 2027-01-02, 19:28 to 21:27 (system clock); about 29 minutes of the GPU in nine launches, the rest waiting for the lock that five agents shared. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6); torch may take 13.6 GB (`set_per_process_memory_fraction(.85)`), one GPU program at a time through `results/coflo150a/gpu.sh`, the process's memory bounded by `results/coflo150a/capped.py`.
- Authority: the owner's directive of 2027-01-02 (B2, priority 1 of part B), given to this agent by the controller of the optimisation session as one item of ten.
- **What kind of progress this is:** a new option and a measurement. **Runtime optimisation** (how large the states are) only; the **selective update of the learned Global factors** is not touched by any arm and was not measured. No default changes, nothing is retrained, no new architecture.
- Code: `coflo/` of `eba26ba3` (Canonical_CoFLO) with the commits of the branch `worktree-wf_631177d4-bb4-1` (worktree `.claude/worktrees/wf_631177d4-bb4-1`); the measurements ran on `33d20906` and `1e22dcf7`, whose `coflo/` is the same. Not merged, not pushed.
- Scenes, all on the partition in force (after WL141B), with the carriers and weights of worklogs 162, 163 and 166: Dining Room 4,107 patches (`results/coflo141b/dining_nofit_1/generator.pt`), Spaceship among pillars 8,228 (`results/coflo140e/trained/pillars_many_1.pt`), LR3 7,152 (`results/coflo140d/shelf/generator.pt`), BMW27 17,757 (responses alone). The patch counts were read from the logs of this batch.
- Evaluation: `evaluation/170/`. Scripts: `experiments/coflo170/`. Raw data: `C:/Projects/ReST-GI/results/coflo170/` (not tracked).

## 1. The question

A patch with a glossy response takes the form k of its states with the least

    (area of the patch / nominal area) x albedo x strayed_k  +  price x (numbers_k + HOLDS where numbers_k > 1)

(`coflo/transport/split_states.py`, `worth`; `PRICE` 4e-5, `HOLDS` 230). The price is an inner parameter that a person guesses for a scene: BMW27 takes 14.2 GB at 4e-5 and was drawn at 4e-4 (worklog 164, 4.3). The directive asks for the price to come from a budget that has a meaning, and worklog 164 for the evidence first: whether the floats held and the peak memory follow one relation, so that a budget in bytes could be honoured.

**Stated before any number of this batch existed** (`results/coflo170/PROGRESS.md`, 19:36; the conditions are the task's, the margins are mine). The hypothesis "a budget can take the place of the price" is rejected if

- R1, image: at equal floats held the budget's layout is worse against path tracing than the price's by more than two seeds of the price's arm differ (images without noise: 16 x 16 samples, no Reconstructor; PSNR in sRGB and relative error, means of the frames 0, 16, 32); or
- R2, time: its frame (state build and image, 4 samples and 1 sample, median of frames in motion) is slower than the price's at equal floats by more than two timings of one arm in one launch differ; or
- R3, memory: the peak device memory does not follow the floats held. Deciding quantity: torch's largest allocation over the builds and frames of an arm. Margin: every arm of every scene within 1.0 GB of **one** line, peak = c + b x floats, fitted over all arms and scenes (1.0 GB is under half of the 2.4 GB between the bound in force, 13.6 GB, and the card's 16). Beside it and not deciding: the same with a constant for every scene; reserved memory; the memory of the card.

## 2. What was built

`SplitResponse(budget=, holds=)` and `FirstHitRenderer(budget=, holds=)`; `split_states.within`, `Rows`, `PAIR`, `StateSplit.held()`; `worth(holds=)`. Default `budget=None`: the price as given; the code path of the default calls the same functions with the same arguments in the same order as before.

- **The unit is floats, not bytes.** `budget` bounds the floats that one incident and one outgoing state hold together (`StateSplit.held()`; worklog 156's "numbers a build holds"): 222 for the flux of a patch (3 colours x (7^2 + 5^2) spatial nodes), 222 for every direction a patch holds, and what full patches and the boundaries of media hold. That count is exact at construction and does not depend on the card, on the light or on a pose. The bytes of the device at the peak are another quantity: a build holds several states and much else (section 4.4), and whether the floats predict them is what R3 asks.
- **The price is found.** The least price at which the states hold no more than the budget, by bisection to the last bit, with the arithmetic of `worth` itself; so a budget equal to the floats of a price gives that price's forms. The price is one unknown for all patches, so the nominal area, which only scales it, drops out (test: other patch sizes of the carrier, the same forms, a price 9 times smaller).
- **Ties and the rest.** Patches of equal area and material change form at the same price, so the count jumps there and a budget between two such jumps is not reached by a price. From the layout of the price that was found, `within` takes every further step of a patch to its next form (the next corner of its lower hull) in the order in which a falling price would bring them; among steps of equal price the order is the index of the patch in the carrier. A step that does not fit is refused and ends its patch; the steps behind it that fit are taken. So the budget is never exceeded, and in the end nobody's next step fits into what is left. What was found is kept (`states.budgeted`: price, floats at that price, steps dealt with patch and forms, steps refused, floats left).
- **What does not choose is counted as it is.** The chain surfaces hold their flux alone (`unseen`), patches that hold everything (`every`) hold everything, an analytic surface holds one form (its largest patch decides, as in `worth`; its step costs what all its patches hold). All of them are in the count.
- **`HOLDS` under a budget.** `HOLDS` is a fit of frame time (worklog 156), no memory. `holds=None` keeps it in the order of the steps (so a budget walks through the same layouts as a falling price); `holds=0` orders by the memory alone (gain in what strays by floats). Both were measured.
- **No light and no pose.** `within` reads the areas of the patches, the carrier's patch sizes, which surface a patch is on and whether that is a mesh, the forms of the responses, and the order of the patches. Nothing else.
- **Not built:** a budget in bytes (section 4.4 says why it has no base yet); forms that are not corners of a patch's hull; a share of the budget per asset for scenes that gain or lose assets (worklog 164, "budget and edits").

## 3. How it was measured

- `experiments/coflo170/arms.py SCENE OUT ARM..`: one renderer at a time, the scene's generator, `reconstructor=None`. Every arm: floats held and the parts; what the budget found; the frame in motion (place, `update(view=)`, `image`; two runs of 30 frames each at 4 samples and at 1, from the edit to the idle device; the motions are those of worklogs 155A, 165 and 166); the steps of a build one after the other; torch's largest allocation and reservation; the images at the frames 0, 16, 32 (16 x 16 samples) against the path-traced references of worklogs 155A (Dining Room, 8,192 samples) and 162 (pillars, 32,768 samples).
- Arms by a price and arms by a budget share every random number (seed 0); one arm of each kind was repeated with seed 1 of the renderer and the camera. A budget written `F@P` is F times the floats that the price P holds, counted in the same process.
- Measures against path tracing as in worklog 165: PSNR of the shown image (sRGB, white at 1), relative L2 of the pixels, the same of means over 8 x 8 pixels ("blocks").
- LR3: no path-traced reference of a placement is kept for the scene as the benchmark has it, and none was made: times, floats and memory only.
- BMW27 (`bmw.py`): the responses alone, as `results/bmw_memory/held.py` loads them; nothing is composed, no renderer is made, so no patch is taken for a chain surface (the scene is the one without glass).
- `relation.py` (no GPU) fits the lines of R3; `report170.py` makes `evaluation/170/`.

**What differs from the plan, and when it was decided.**
- *The place of an arm in its process moves torch's peak* (seen in the probe, before any deciding number): a renderer that is dropped leaves 1.3 GB (Dining Room) to 2.0 GB (pillars) allocated, so the same forms took 4.06 GB as the first arm of a process and 4.66 GB as a later one. From then on every arm records what earlier arms had left (`base_gb`), and the same forms were measured at several places. The stated quantity stays the deciding one; the peak less what was left is given beside it.
- *LR3 without images* (decided before its launch, for the GPU time and for want of a reference).
- *One assertion of the new tests was wrong and was taken out* (that `holds=0` gives directions to more patches at every budget; the design does not promise it). The code was not changed for it.

## 4. Results

### 4.1 Tests

`tests/test_coflo_budget.py`, new, 8 tests (`experiments/coflo170/one_test.py`, one process):

- `within` on a small carrier (a mesh of twelve patches, four of them equal, one that does not choose; an analytic surface of four): for budgets from the flux alone to everything, 9,973 floats apart, the count is that of the forms, never above the budget, never falls as the budget grows, and nobody's next form fits into what is left; the same budget gives the same forms twice; a budget below the flux alone is a `ValueError`.
- The count of a price brings its forms back: 9 prices, with `HOLDS` and with `holds=0`, nothing dealt.
- Four equal patches and a budget for two: the first two in the carrier's order get the step, and it is said which; with one float less the second, which holds its flux beside, does not fit and the third does.
- Other patch sizes of the carrier (the nominal area): the same forms, the price found 9 times smaller. `holds=0` gives other forms.
- `SplitResponse` on a room with a mesh: **without a budget the forms are those of the rule as it was written before** (written out again in the test), at the prices of a list at which the patches of the mesh do not all hold the same, at 0 and at 1e3, with and without chain surfaces, and `worth` gives what it gave; `holds` without a budget is a `ValueError`.
- `SplitResponse(budget=)`: the states hold what `within` counted, at budgets from the flux alone to twice everything, with both `holds`; what it holds, given as a budget, gives the same forms again; a budget above everything gives the forms of price 0.
- The count of a price as a budget: the same forms, and **the same answers to the bit** (`respond` on a random state), with and without chain surfaces, which keep their flux alone.
- No pose enters: the ball moved and turned, the same forms.

| log | files | result |
| --- | --- | --- |
| `tests_1.log`, 19:44, before the first commit | test_coflo_budget, test_coflo_split_states | 7 of 8 (one assertion of the test itself was wrong, see section 3), 23 of 23 |
| `tests_2.log`, 21:23, on the committed code | test_coflo_budget 8, test_coflo_split_states 23, test_coflo_borders 7, test_coflo_medium_numbers 9, test_coflo_first_hit_tracer 11 | 58 tests, no failure, no error |

The other test files of `tests/` were not run.

### 4.2 Dining Room, 512 x 512

| arm | floats held | patches with directions (parts) | price found; steps dealt; floats left | frame, 4 samples, ms (two runs) | frame, 1 sample, ms (two runs) | build, steps one after the other, ms | torch at most, GB | less what earlier arms left, GB | PSNR, dB | L2, % | blocks, % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| price 2e-5 | 16,058,814 | 358 (4) |  | 14.79 (15.00, 14.58) | 14.84 (15.16, 14.51) | 13.07 | 4.96 | 2.84 | 35.651 | 9.798 | 2.763 |
| budget 16,058,814 | 16,058,814 | 358 (4) | 1.95e-5; 0; 0 | 14.97 (14.58, 15.35) | 14.78 (14.36, 15.20) | 14.49 | 5.05 | 2.84 | 35.651 | 9.798 | 2.763 |
| budget 16,058,814, holds=0 | 16,053,930 | 400 (2) | 4.14e-5; 0; 4,884 | 14.25 (14.09, 14.41) | 13.32 (13.42, 13.23) | 13.30 | 4.81 | 2.72 | 35.656 | 9.784 | 2.714 |
| price 4e-5 (the default) | 14,613,372 | 297 (2) |  | 13.89 (14.05, 13.72) | 13.45 (13.12, 13.78) | 12.00 | 4.06 (first of its process) | 3.20 | 35.652 | 9.787 | 2.725 |
| price 4e-5, once more (first of another process) | 14,613,372 | 297 (2) |  | 13.79 (13.92, 13.66) | 13.21 (13.27, 13.16) | 12.62 | 4.06 (first) | 3.20 | 35.652 | 9.787 | 2.725 |
| price 4e-5, seed 1 | 14,613,372 | 297 (2) |  | 13.85 (13.95, 13.75) | 13.58 (13.24, 13.92) | 12.11 | 4.63 | 2.53 | 35.638 | 9.457 | 2.740 |
| budget 14,613,372 | 14,613,372 | 297 (2) | 3.91e-5; 0; 0 | 13.92 (13.71, 14.14) | 13.11 (13.07, 13.14) | 12.14 | 4.66 | 2.53 | 35.652 | 9.787 | 2.725 |
| budget 14,613,372, holds=0 | 14,612,040 | 397 (3) | 5.28e-5; 2; 1,332 | 14.12 (14.09, 14.15) | 13.53 (13.53, 13.53) | 13.01 | 4.89 | 2.69 | 35.656 | 9.785 | 2.715 |
| budget 14,613,372, holds=0, seed 1 | 14,612,040 | 397 (3) | 5.28e-5; 2; 1,332 | 14.15 (14.05, 14.25) | 14.10 (13.66, 14.54) | 12.39 | 4.82 | 2.71 | 35.642 | 9.454 | 2.736 |
| price 7e-5 | 7,289,370 | 200 (2) |  | 13.31 (13.38, 13.24) | 12.77 (12.32, 13.22) | 12.65 | 4.70 | 2.39 | 35.649 | 9.805 | 2.775 |
| budget 7,289,370 | 7,289,370 | 200 (2) | 6.84e-5; 0; 0 | 13.28 (13.07, 13.49) | 12.58 (12.70, 12.47) | 11.37 | 4.77 | 2.38 | 35.649 | 9.805 | 2.775 |
| budget 7,289,370, holds=0 | 7,289,370 | 328 (2) | 1.12e-4; 0; 0 | 13.61 (13.44, 13.77) | 12.78 (12.78, 12.77) | 12.83 | 4.65 | 2.52 | 35.640 | 9.793 | 2.741 |
| budget 10,960,029 (0.75 of the default's floats) | 10,959,918 | 210 (2) | 6.08e-5; 2; 111 | 13.42 (13.60, 13.25) | 13.24 (13.00, 13.48) | 11.66 | 4.62 | 2.44 | 35.660 | 9.783 | 2.710 |
| budget 10,960,029, holds=0 | 10,957,032 | 381 (3) | 6.84e-5; 3; 2,997 | 14.18 (14.33, 14.03) | 13.86 (13.45, 14.28) | 12.36 | 5.26 | 2.66 | 35.646 | 9.789 | 2.721 |
| budget 21,920,058 (1.5 of the default's floats) | 21,906,516 | 380 (6) | 1.52e-5; 7; 13,542 | 16.36 (15.97, 16.74) | 16.19 (16.01, 16.38) | 14.86 | 5.30 | 3.14 | 35.655 | 9.795 | 2.738 |

- **A budget equal to the floats of a price gives that price's forms**, at all three prices: the same parts, no step dealt, nothing left, and the same error against path tracing to the last digit given. The images of two runs of the same forms are not equal to the bit: they differ by at most 2.6e-6 (3.4e-5 of the image mean), in another process as in the same one; that is the floor of the renderer, not of the budget. The numbers every patch holds are equal.
- **Noise.** Two seeds of the default: 0.014 dB, 0.33 points of L2, 0.015 points of blocks. The same forms timed three times (4e-5, its budget, once more): 13.89, 13.92, 13.79 ms at 4 samples and 13.45, 13.11, 13.21 at 1; the two runs of one arm differ by 0.06 to 0.77 ms at 4 samples (median 0.33) and by up to 0.90 ms at 1 sample (median 0.48).
- **`holds=0` at equal floats** gives directions to more patches and fewer to each (397 patches in place of 297 at the default's floats, 328 for 200 at those of 7e-5). Against path tracing it is 0.004, 0.004 (seed 1) and 0.005 dB better and once 0.009 dB worse (at the floats of 7e-5): all within the 0.014 dB of two seeds. Its frame at 4 samples is 0.23 and 0.30 ms slower at the default's floats (two seeds), 0.30 and 0.33 ms slower at those of 7e-5 (against the price and against its budget), 0.76 ms slower at 0.75 of the default's floats, and 0.54 and 0.72 ms faster at the floats of 2e-5, where the price's layout has four parts and this one two.
- **Among our own images** (the arms share every random number; not the judge): `holds=0` differs from the price's arm of equal floats by 0.09 % of blocks at the default's floats, 0.20 % at those of 2e-5, 0.39 % at those of 7e-5; 2e-5 and 7e-5 differ from the default by 0.19 % and 0.41 %; two seeds by 0.72 %.
- The prices of worklog 156 hold other floats here than there (43.4, 25.3 and 10.0 M then; 16.1, 14.6 and 7.3 M now). Then the scene had 4,055 patches of the partition before WL141B, and the chain surfaces (957 patches here) did not yet hold their flux alone (worklog 158E). Which of the two makes the difference was not separated.

### 4.3 Spaceship among pillars, 640 x 360

| arm | floats held | patches with directions (parts) | price found; steps dealt; floats left | frame, 4 samples, ms (two runs) | frame, 1 sample, ms (two runs) | build, steps one after the other, ms | torch at most, GB | less what earlier arms left, GB | PSNR, dB | L2, % | blocks, % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| price 4e-5 (the default) | 3,721,164 | 88 (6) |  | 22.56 (22.57, 22.56) | 20.56 (20.55, 20.58) | 19.86 | 6.18 (first of its process) | 4.64 | 38.945 | 5.331 | 1.061 |
| price 4e-5, seed 1 | 3,721,164 | 88 (6) |  | 22.61 (22.66, 22.57) | 20.77 (20.56, 20.97) | 19.87 | 7.39 | 3.89 | 39.046 | 5.123 | 1.075 |
| budget 3,721,164 | 3,721,164 | 88 (6) | 3.90e-5; 0; 0 | 22.38 (22.54, 22.22) | 20.78 (20.70, 20.86) | 19.66 | 7.42 | 3.90 | 38.945 | 5.331 | 1.061 |
| budget 3,721,164, holds=0 | 3,721,164 | 282 (12) | 8.94e-5; 1; 0 | 24.25 (23.93, 24.56) | 22.72 (22.96, 22.48) | 21.64 | 7.45 | 3.91 | 38.948 | 5.331 | 1.059 |
| budget 2,790,873 (0.75) | 2,788,764 | 34 (3) | 8.85e-5; 0; 2,109 | 21.87 (21.58, 22.16) | 20.20 (20.06, 20.34) | 19.03 | 7.65 | 3.81 | 38.933 | 5.331 | 1.064 |
| budget 7,442,328 (2) | 7,441,884 | 282 (12) | 1.07e-5; 0; 444 | 25.06 (24.75, 25.37) | 23.21 (23.40, 23.02) | 22.38 | 7.84 | 4.31 | 38.942 | 5.322 | 1.054 |
| budget 7,442,328, holds=0 | 7,441,884 | 480 (19) | 2.12e-5; 2; 444 | 27.86 (27.83, 27.89) | 27.90 (27.25, 28.55) | 26.09 | 8.18 | 4.33 | 38.932 | 5.323 | 1.054 |

- 3,078 of the 8,228 patches are chain surfaces; they hold their flux alone in every arm and are counted. The flux of 8,228 patches alone is 1.83 M floats: half of what the default holds.
- The budget of the default's floats gives the default's forms. Its image differs from the default's by at most 7.8e-4 at a pixel (0.6 % of the image mean; blocks 0.000 %): two runs of one layout are not equal to the bit here either. Two seeds differ by 0.10 dB against path tracing, and by 0.68 % of blocks among themselves; `holds=0` differs from the price's arm of equal floats by 0.05 %, twice the floats by 0.11 %, three quarters by 0.07 %.
- **`holds=0` is slower**: 24.25 against 22.56 and 22.38 ms at equal floats (+1.7 and +1.9 ms, at 1 sample +2.2 and +1.9), and 27.86 against 25.06 ms at twice the floats (+2.8), where two runs of one arm differ by 0.01 to 0.63 ms at 4 samples (median 0.32) and by up to 1.30 ms at 1 sample. Its image is not better: +0.003 dB and -0.010 dB.
- Neither twice the floats nor three quarters of them changes the image against path tracing beyond what seeds differ by (38.942 and 38.933 against 38.945 dB); twice the floats costs 2.5 ms of a frame.

### 4.4 LR3, 640 x 360 (no images)

| arm | floats held | patches with directions (parts) | price found; steps dealt; floats left | frame, 4 samples, ms (two runs) | frame, 1 sample, ms (two runs) | build, steps one after the other, ms | torch at most, GB | less what earlier arms left, GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| price 4e-5 (the default) | 84,856,170 | 2,599 (4) |  | 25.68 (25.66, 25.70) | 24.50 (24.53, 24.46) | 23.54 | 8.16 (first of its process) | 6.84 |
| budget 84,856,170 | 84,856,170 | 2,599 (4) | 3.98e-5; 0; 0 | 25.80 (25.80, 25.81) | 24.53 (24.45, 24.61) | 23.38 | 8.22 | 5.59 |
| budget 84,856,170, holds=0 | 84,855,726 | 3,090 (7) | 5.85e-5; 3; 444 | 27.32 (27.45, 27.20) | 26.25 (26.32, 26.17) | 25.31 | 8.40 | 5.75 |
| budget 63,642,127 (0.75) | 63,641,628 | 2,363 (5) | 7.23e-5; 3; 499 | 23.83 (23.75, 23.91) | 22.68 (22.50, 22.85) | 21.64 | 7.96 | 5.29 |
| budget 169,712,340 (2) | 131,450,640 | 3,441 (5) | 0; 0; 38,261,700 | 41.63 (41.71, 41.55) | 40.03 (39.45, 40.61) | 28.15 | 9.23 | 6.54 |
| budget 169,712,340, holds=0 | 131,450,640 | 3,441 (5) | 0; 0; 38,261,700 | 40.90 (40.91, 40.88) | 39.15 (39.24, 39.07) | 28.57 | 9.26 | 6.54 |

- The budget of the default's floats gives the default's forms and its time (25.80 against 25.68 ms).
- **`holds=0` is slower** at equal floats: 27.32 against 25.68 and 25.80 ms (+1.6 and +1.5 ms; at 1 sample +1.7), where the two runs of an arm differ by 0.01 to 0.25 ms at 4 samples. It gives directions to 3,090 patches in place of 2,599.
- Three quarters of the floats: 23.83 ms (1.9 ms less than the default). No image was compared in this scene, so nothing is said of what that costs.
- Twice the default's floats is more than the scene can hold: with every direction that the responses tell apart LR3 holds 131.5 M floats, and the budget leaves 38.3 M unused. That layout takes 41.6 ms a frame (40.9 the second time: the two arms are the same layout).

### 4.5 Floats held against the peak memory

`relation.py`, `results/coflo170/relation.json`; 28 arms (Dining Room 15, pillars 7, LR3 6). GB are 2^30 bytes.

| quantity | one line for all scenes | one slope, a constant a scene | a line a scene |
| --- | --- | --- | --- |
| **torch's largest allocation (the stated quantity)** | 5.38 GB + 31.6 bytes a float; **worst arm 2.59 GB off** (pillars, twice the floats, holds=0); rms 1.29 | Dining Room 4.47, LR3 6.53, pillars 7.35 GB + 22.2 bytes a float; worst 1.24 GB | Dining Room 4.49 GB + 20.9 B (worst 0.71); LR3 6.61 GB + 21.3 B (0.14); pillars 6.61 GB + 191.5 B (1.10) |
| the same less what earlier arms of the process had left allocated | 2.91 GB + 32.6 B; worst 1.62 GB | 2.49, 4.44, 4.03 GB + 18.3 B; worst 0.95 GB | 2.07 GB + 52.0 B (0.42); 4.65 GB + 16.0 B (0.93); 3.73 GB + 87.3 B (0.60) |
| the same, without the first arm of a process | 2.83 GB + 31.5 B; worst 1.29 GB | 2.38, 3.92, 3.93 GB + 21.8 B; worst 0.31 GB | 2.07 GB + 46.5 B (0.17); 4.11 GB + 19.8 B (0.08); 3.49 GB + 119.9 B (0.01) |
| torch's largest reservation | 8.11 GB + 26.9 B; worst 3.09 GB | 6.98, 10.21, 10.71 GB + 8.6 B; worst 1.69 GB | Dining Room 7.45 GB - 28.4 B (0.92); LR3 10.07 GB + 10.1 B (0.59); pillars 10.22 GB + 121.6 B (1.59) |
| the card: in use after a frame at most, less what it held before the process | 8.34 GB + 26.2 B; worst 2.09 GB | 7.64, 9.05, 9.83 GB + 20.8 B; worst 0.97 GB | 8.25 GB - 28.4 B (0.92); 8.82 GB + 23.4 B (0.92); 9.60 GB + 72.1 B (0.82) |

- **One relation for all scenes does not hold.** The scenes differ by what they hold beside the states: the Dining Room needs 4.1 GB at 14.6 M floats, the pillars 6.2 GB at 3.7 M, LR3 8.2 GB at 84.9 M (first arm of a process each). The floats of the two states are 58 MB, 15 MB and 339 MB of that: 1.3 %, 0.2 % and 3.9 %.
- **Within a scene the peak rises with the floats, at another rate in every scene:** 46.5 bytes a float in the Dining Room, 19.8 in LR3, 119.9 among the pillars (the peak less what was left, without first arms). A float held is 4 bytes in one state; a build holds several states, and the patches that hold directions bring structures of their own. At equal floats `holds=0`, which gives directions to more patches, needs 0.13 to 0.22 GB more in the Dining Room (2.69 against 2.53; 2.52 against 2.39; 2.66 against 2.44), 0.16 GB more in LR3 and 0.01 to 0.02 GB more among the pillars, and 0.12 GB less in the Dining Room at the floats of 2e-5, where it has two parts for four. So the floats alone do not fix the peak within a scene either; there the differences are 0.1 to 0.3 GB.
- **The place of an arm in its process moves the stated quantity.** After a renderer is dropped (no reference of the script is left, `gc.collect()`, `empty_cache()`), 1.2 to 2.0 GB stay allocated (Dining Room 0.86 -> 2.1 GB, pillars 1.54 -> 3.5, LR3 1.32 -> 2.6), and a later arm stands on them. The same forms as first arm and as a later one: 4.06 and 4.66 GB (Dining Room), 6.18 and 7.42 (pillars), 8.16 and 8.22 (LR3). Two later arms of the same forms agree to 0.02 to 0.09 GB, and to 0.01 GB less what was left; the first arm of two processes agrees to the megabyte (4.057 GB twice). Whether what stays is kept for reuse by the scene's adapter and carrier or is lost was not looked into.
- Reserved memory and the memory of the card follow the floats less well than the allocation does (they keep what earlier builds reserved).

### 4.6 BMW27: the forms, the responses alone

`bmw.py`, `results/coflo170/bmw.json`, `bmw.log`. 17,757 patches, 19 materials. Nothing was composed: these are the forms and their floats, no time, no memory of a build, no image. A response with its forms is made in 4.8 to 5.1 s by a price and in 5.2 to 5.5 s by a budget.

| arm | floats held (MB of the two states) | patches with directions | material 1 (rough plastic, 4,608 patches): directions a patch | what the budget found |
| --- | --- | --- | --- | --- |
| price 4e-4 (as it was drawn) | 19,356,846 (74) | 856 | flux alone | |
| price 6e-5 | 167,387,112 (639) | 8,087 | 64 on all | |
| price 4e-5 (the default; 14.2 GB by the record) | 488,769,630 (1,865) | 8,659 | 354 on all | |
| budget 167,387,112 (the floats of 6e-5) | 167,387,112 | 8,087 | 64 on all | price 6.00e-5; the forms of 6e-5; nothing dealt, nothing left |
| budget 291,916,962 | 291,916,902 | 8,391 | 256 on 2,586, 64 on 2,022 | price 4.809e-5, at which the states hold 183,733,194; 2,541 steps dealt, 2,538 of them at one price; 60 floats left |
| budget 291,916,962, holds=0 | 291,916,902 | 10,745 | 256 on 2,074, 64 on 2,534 | price 4.809e-5, at it 205,550,688; 2,031 steps dealt, 2,026 at one price; 60 left |
| budget 381,395,447 | 381,395,334 | 8,454 | 256 on all | price 4.523e-5, at it 381,374,688; 6 steps dealt; 113 left |
| budget 469,084,363 | 469,084,224 | 8,517 | 354 on 3,935, 256 on 673 | price 4.374e-5, at it 384,436,734; 3,896 steps dealt, 3,890 at one price; 139 left |

- **The tie of worklog 164 (4.3, "discrete choice") is there, and it is large.** Material 1 has 4,608 patches. Just above the price 4.8087e-5 the states hold 183.7 M floats; at that price the budget of 292 M gave 256 directions in place of 64 to 2,538 patches whose step has exactly one price, before it was used up, and 2,022 more patches of the material still held 64. At 4.523e-5 all 4,608 hold 256 and the states hold 381.4 M floats: almost 200 M floats lie between two neighbouring answers of a price. The next step, from 256 to 354 directions at 4.3742e-5, is of the same kind (3,890 steps of one price dealt for the budget of 469 M). The budgets of 292 M and 469 M fall into these gaps; they are met to 60 and 139 floats by giving the step to the equal patches in the order of the carrier.
- **Which budget "fits 12 GB" is not known.** The three budgets are 488.8 M floats less 2.2 GB (what 4e-5 needs above 12 GB by the record, 14.2 GB) at three rates: 12 bytes a float (three states of float32; near what the records of `results/bmw_memory` give between 6e-5 and 4e-5), 22 (the common rate of this batch, section 4.5) and 120 (the pillars' own). They give 292 M, 381 M and 469 M floats. The rates of section 4.5 differ sixfold between scenes and none was measured on BMW27, so each of the three is an assumption, and none of these layouts was built into a renderer.
- `holds=0` gives directions to 10,745 patches in place of 8,391 at the same floats.

## 5. Verdict by the stated rule

The rule names three conditions; one of them is enough.

| condition | what was found | by the rule |
| --- | --- | --- |
| R1: the budget's layout worse against path tracing than the price's at equal floats, by more than seeds differ | with `HOLDS` kept (the default of the new argument) the layout **is** the price's, at every count tried (Dining Room at the floats of 2e-5, 4e-5, 7e-5; pillars; LR3). With `holds=0`: Dining Room +0.004, +0.004, +0.005, -0.009 dB against 0.014 dB between seeds; pillars +0.003, -0.010 dB against 0.10 dB | not met |
| R2: or slower, by more than two timings of one arm differ | with `HOLDS` kept: the same forms; 13.92 against 13.89 ms, 22.38 against 22.56, 25.80 against 25.68 (two runs of an arm differ by 0.3 ms in the median). With `holds=0`: **slower** among the pillars (+1.7 to +2.8 ms) and in LR3 (+1.5 to +1.6 ms), far beyond what runs differ by; in the Dining Room +0.23 to +0.76 ms at three of the four counts tried, which is within or at the edge of what runs differ by there (0.06 to 0.77), and 0.5 to 0.7 ms faster at the fourth | not met with `HOLDS` kept; **met with `holds=0`** |
| R3: or the peak memory does not follow the floats held, every arm within 1.0 GB of one line over all scenes | the worst arm is 2.59 GB off the one line; with a constant for every scene 1.24 GB off (0.31 GB by the peak less what was left, without first arms), at rates of 20 to 120 bytes a float from scene to scene | **met** |

**By the stated rule the hypothesis is rejected, on R3:** a budget of floats does not say how much of the card a scene takes, so a budget in bytes cannot be honoured from the floats alone, and a budget of floats does not keep a scene inside the card. What the rule does not reject: the budget as a way to find the price. It is met and never exceeded, it gives back the forms of a price from that price's count, and with `HOLDS` kept it costs neither image nor time at equal floats. Ordering by the memory alone (`holds=0`) is rejected on R2 in two of three scenes.

## 6. Own assessment (not a verdict)

- My margin for R3 asked for one line over all scenes. That was the strict reading of "one relation across scenes", and it was bound to fail once the scenes' fixed parts were seen: they differ by 2 to 3 GB, while the states that a budget moves are 15 to 340 MB. I do not loosen it afterwards. The fact that a later reader may want beside it: with the scene's own constant the peak is predicted to 0.3 GB in these three scenes, but the constant is known only after the scene was built once, and the rate differs sixfold between scenes.
- In these three scenes the states are 0.2 to 4 % of the peak. A budget on them is a handle on frame time (LR3: 23.8, 25.7, 41.6 ms at 64, 85, 131 M floats) more than on memory. BMW27 is the scene where the states are a large part (section 4.6), and it was not composed here.
- `HOLDS` does under a budget what it does under a price: it keeps directions off many small patches. The three scenes agree on that (more patches with directions at equal floats: slower, no better image). This is evidence for keeping a fee of that kind; it says nothing on whether 230 is the right number.
- The budget moved the pictures against path tracing by less than seeds do in both scenes that had a reference, also at three quarters and at twice the default's floats. That is the finding of worklog 156 again (the price hardly shows against path tracing in the whole image), not a new one, and it says nothing of single patches (the armrest of LR3, worklog 164 section 4.3, was not looked at).

## 7. Limits, and what was not done

- **Memory.** One process a scene, several arms a process: the stated quantity depends on the place of an arm (section 4.5). No arm ran in a process of its own but the first of each launch. torch's counters only: what OptiX, Dr.Jit and the driver hold outside torch is in the card's number alone, which was sampled after frames and is not a peak.
- **Images** in two scenes, three frames each, one seed pair; LR3 has none. The judge is the whole image; no patch or region was judged apart.
- **Times** inside launches that had the card alone, 2 x 30 frames an arm; other agents' launches ran between mine, none beside.
- **BMW27** was not composed: the forms only. Its chain surfaces are not known without a renderer, so none is pinned to its flux there. The budgets "for 12 GB" rest on a record of another batch (14.2 GB at 4e-5) and on rates measured in other scenes or taken from records; none of them was checked on BMW27.
- **The rule itself.** Only corners of a patch's lower hull are taken; the order among equal steps is the order of the patches in the carrier, so of two equal chairs the first in the scene file gets the directions first. No other order was tried. The rest of a budget goes to whoever's step fits, also far down the order.
- **Not done:** a budget in bytes; an image check of LR3; the worst patch beside the mean (worklog 164, 4.3, "the more important point"); assets that come and go; a run of the code before the change for an image comparison of the default (the forms are shown equal by the tests; two runs of one code differ by 2.6e-6, so images cannot show more than that); Lego and the other two Spaceship scenes; the Reconstructor was off everywhere.
- **The default** is unchanged and nothing here is adopted.

## 8. Files

- Code: `coflo/transport/split_states.py` (`worth(holds=)`, `PAIR`, `Rows`, `within`, `StateSplit.held`, `SplitResponse(budget=, holds=)`), `coflo/rendering/first_hit.py` (`FirstHitRenderer(budget=, holds=)`), `tests/test_coflo_budget.py`.
- Scripts: `experiments/coflo170/` (`run.sh`, `arms.py`, `bmw.py`, `relation.py`, `report170.py`, `one_test.py`).
- Raw data: `C:/Projects/ReST-GI/results/coflo170/` (`PROGRESS.md`, `dining.json`, `pillars.json`, `lr3.json`, `bmw.json`, `relation.json`, the `.npz` of the arms, the logs).
- Package: `evaluation/170/` (`index.html`, `index.pdf`, figures, `summary.json` with every number of this record, `manifest.json`).
