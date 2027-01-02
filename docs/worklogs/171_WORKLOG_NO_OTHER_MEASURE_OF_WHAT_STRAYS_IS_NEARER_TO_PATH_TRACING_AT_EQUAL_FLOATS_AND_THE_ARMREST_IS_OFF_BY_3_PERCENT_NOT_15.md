# WL171 — No other measure of what strays is nearer to path tracing at equal floats, and the armrest is off by 3 %, not 15

Append-only record. A new number: item B1 of the owner's directive (`evaluation/164/sources/00_directive.txt`), worklog 164 sections B1 and 4.3 (its last points), claim C10 of its section 3, and the diagnosis "armrest on the present partition; forms by mean and worst case" of its section 10. The owner classifies.

- Date: 2027-01-02, 22:14 to 23:07 (system clock; two attempts that were cut: the PC's stop of 22:18, and the end of the third attempt at 23:07), and 2027-01-03, 00:38 to 01:50. About 25 minutes of the GPU in five launches (one of 3 s that failed, `forms` 23:04 to 23:07, A 00:53 to 01:00, B 01:16 to 01:25, C 01:37 to 01:45); the rest was waiting for the lock that five agents shared. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8.0 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6); torch may take 13.6 GB (`set_per_process_memory_fraction(.85)`), one GPU program at a time through `results/coflo150a/gpu.sh`, the process's memory bounded by `results/coflo150a/capped.py`.
- Authority: the owner's directive of 2027-01-02 (B1), given to this agent by the controller of the optimisation session as one item of eight.
- **What kind of progress this is:** a measurement. It concerns the **runtime representation** (which directions a patch's states hold); the **selective update of the learned Global factors** is not touched by any arm and was not measured. No default changes, nothing is retrained, no new architecture, and nothing of `coflo/` or `tests/` is changed.
- Code: the main checkout at `d1685e08` (Canonical_CoFLO, after the merges of worklogs 170 and 175). The other measures are put in at run time (`experiments/coflo171/lib171.py`: the module attributes `split_states.shorter`, `worth` and `within` are replaced inside a `with`, and put back). Not committed by this agent. **The checkout moved while this batch ran:** `coflo/` stood at `d1685e08` through the launches A and B and the third attempt's `forms` (every number of the condition, the armrest, the forms and the choices); at 01:38:42 to 01:38:57 others merged worklogs 179, 166A and 174 into it (`8a0236a4`; `coflo/physical/mesh_scene.py`, `coflo/transport/cluster_relation.py` and `.cu`), began a further merge that was still open at 01:48, and at 01:40:43 `coflo/transport/standing_light.py` was edited. Launch C (the seeds 1 and 2 of the three arms, beside the condition) ran from 01:37:45 to 01:45:05: LR3's process began at 01:37:55, the Dining Room's at 01:39:34, the Spaceship's at 01:41:30. What that did to its numbers: section 4.6.
- Scenes, all on the partition in force (after WL141B), with the carriers and weights of worklogs 162, 163, 166 and 170: LR3 with the shelf, 7,152 patches (`results/coflo140d/shelf/generator.pt`), Spaceship among pillars 8,228 (`results/coflo140e/trained/pillars_many_1.pt`, named by `results/coflo162/three/pillars.generator`), Dining Room 4,107 (`results/coflo141b/dining_nofit_1/generator.pt`). The patch counts were read from the logs of this batch.
- Evaluation: `evaluation/171/`. Scripts: `experiments/coflo171/`. Raw data: `C:/Projects/ReST-GI/results/coflo171/` (not tracked).

## 1. The question

A patch with a response that is not diffuse takes the form k of its states with the least

    (area of the patch / nominal area) x albedo x strayed_k  +  price x (numbers_k + HOLDS where numbers_k > 1)

(`coflo/transport/split_states.py`, `worth`; `strayed` from `coflo/transport/lobes.py`, `shorter`). `strayed_k` is, for light that arrives **evenly** from all sides, the share of the sent flux that form k sends into another outgoing direction bin than the response itself: a mean over the incident directions, weighted by their projected solid angle. The first term is weighted by the patch's **area**. Worklog 164 names two suspected defects: (a) even light hides forms that are poor for some incident directions; (b) small patches (trim, narrow glossy edges, the armrest of LR3's sofa) take poor forms while they matter in the image, because the distortion is a flux and the image error is per pixel.

**The rejection condition** is the task's. It was written into `results/coflo171/PROGRESS.md` at 22:14 and again at 22:50 on 2027-01-02, before any image of an arm existed; the size of "small" and the armrest's patches were fixed at 00:43 on 2027-01-03 from the areas and the patch map alone, before the first image. "The rule's measure is a defect" is **rejected** if no arm (the 0.95 quantile of what strays over the incident directions; its worst case; the mean without the area weight), at an **equal number of floats held**, is nearer to path tracing than the present rule by more than seeds differ, neither in the whole image nor in the region of the small patches. Fixed with it:

- "nearer": relative L2 of the linear image against the path-traced reference (whole image; the pixels of the mask), mean over the scene's frames; images with the scene's generator, 16 x 16 samples a pixel, no Reconstructor. Blocks of 8 x 8 pixels and PSNR are given beside it and do not decide.
- "seeds differ": largest less smallest of that measure over the seeds 0, 1, 2 of the present rule (seed of the renderer and of the camera's numbers). An arm is nearer if present(seed 0) less arm(seed 0) is more than that, in one scene and one of the two regions.
- "equal floats": a budget of the floats that the present rule holds at its price (`SplitResponse(budget=)`, worklog 170; `within` finds the price and deals out the rest), so an arm never holds more than the present rule.
- "small patches": the pixels whose first-hit patch chooses among forms (its response is not diffuse, it is no chain surface) and has an area below **0.25 of the nominal area** (a patch of half the carrier's least patch size on a side). Beside it: all pixels of patches that choose.
- LR3's armrest is given apart and does not enter the condition.

Added beside the condition at 01:10 on 2027-01-03, after the Spaceship's and the Dining Room's images and before LR3's: the three arms at the seeds 1 and 2 as well, so that "present less arm" is given three times on equal random numbers. It does not decide.

## 2. What was built

Nothing in `coflo/`. In `experiments/coflo171/lib171.py`:

- **What strays, by incident direction.** `by_direction(operator)` repeats the lines of `lobes.shorter` and keeps, for every form that `shorter` makes, what strays for a unit of flux arriving at every single node i of the response's incident lattice (196 nodes of one azimuth sector in four rings of equal cosine steps; the weights m_i are their projected solid angles), as a share of the mean albedo. The mean with the weights m_i is the number of `lobes.shorter`, to the bit (checked in every scene). `q95`: the least value that nodes holding 0.95 of the projected solid angle stay below. `worst`: the largest over the nodes. No ray, no light and no pose enter.
- **The order of forms.** `shorter_by(statistic)` stands in for `lobes.shorter` inside `split_states`: the same candidate forms, the fewest numbers first, a form left out where it strays no less than one of fewer numbers, by the chosen statistic.
- **Without the area.** `measure(statistic, area=False)`: `worth` and `within` see a carrier whose patches all have the nominal area. At equal floats the value itself drops out.
- **Equal floats.** Every arm is built with `budget=` the floats of the present rule (`StateSplit.held()`), so the price is found per arm. The present rule by a budget of its own floats gives its own forms again, patch by patch (checked in every scene, as worklog 170 found).
- **A check of every arm.** `arms.py` compares the numbers that every patch of the renderer holds with what `forms.py` counted from the responses alone for that measure (`same_as_forms`): equal in every arm of every scene.

## 3. How it was measured

- `forms.py` (scene by scene, no ray traced for the measures): every form of every response that is not diffuse with its mean, 0.95 quantile and worst case; which forms each measure keeps; the forms every patch takes under the present rule, under the three other measures at equal floats, and for the size of the effect at half the price and with every direction.
- `arms.py`: one renderer at a time, the scene's generator, `reconstructor=None`. Every arm: floats held and their parts; what the budget found; the frame in motion (place, `update(view=)`, `image`; two runs of 30 frames each at 4 samples and at 1, medians; the motions of worklogs 155A, 165 and 166); the steps of a build; torch's largest allocation; the images without noise (16 x 16 samples) at the scene's frames against the path-traced reference. Frames: Spaceship and Dining Room 0, 16, 32 of their motions (references of worklogs 162, 32,768 samples, and 155A, 8,192 samples); LR3 at rest and with the sofa 12 cm from its place (no reference of these was kept: traced here by Mitsuba on the adapter's camera rays, two halves of 1,024 samples each).
- **LR3's armrest as worklog 158A saw it.** Worklog 158A section 4 measured the armrest without the generator, in the light that was scattered exactly twice, in the image box rows 200 to 262, columns 64 to 108, on the partition of 7,052 patches of the scene without the shelf. Here: the renderer without a generator (`gen=0`), of whose image the part read from the state is that light; against that light path traced (depth 3 less depth 2 with the same rays and random numbers, two halves of 1,024 samples); at rest and with the sofa moved; in the same box, and on the armrest's patches of the partition in force (the 48 patches of the sofa's own shapes that the camera sees in rows 196 to 284, columns 62 to 124 at rest; 21 of them hold the flux alone under the present rule).
- Noise: the seeds' spread as stated; for LR3 also the L2 without the reference's noise (the product of the differences to the two halves) in brackets; the two halves of the references differ by 7.3 % (all light) and 17.6 % (scattered twice) in L2, so LR3's plain L2 holds the same reference noise in every arm.
- What was taken again: nothing of this item was written in the windows of the two stops (the first result file is of 22:59). The forms of the Dining Room were being written when the third attempt ended (23:07; no checks, four arms missing) and were made again whole at 00:53 (the cut copy: `forms_dining_cut_2307.*`; its five arms that existed hold the same floats in the new file).

## 4. Results

### 4.1 Checks (the probe)

In LR3, the Spaceship among pillars and the Dining Room: lib171's forms by the mean are those of `lobes.shorter` to the bit; the forms every patch takes with the measure "mean, by area" inside `lib171.measure` are the renderer's; a budget of the present rule's floats gives the price's forms again (price found 3.98e-5, 3.90e-5, 3.91e-5 where 4e-5 was given; nothing dealt, nothing refused). In all 48 drawn arms whose measure `forms.py` has (of 50; the two with the armrest's patches pinned are not among its arms), the renderer's states hold what `forms.py` counted, patch by patch.

### 4.2 The armrest on the partition in force (claim C10)

**Which forms its patches take.** Of the armrest's 48 patches (areas 0.024 to 1.0 nominal areas, median 0.26), the present rule leaves 21 with the flux alone and gives 27 the whole response (93 numbers). The 21 are the narrow strips of the rounded edges (figure 10). At equal floats: the 0.95 quantile gives directions to 29 (5 of them a form of 28 numbers), the worst case to 26, the mean without the area to all 48; half the price to 41.

**The light scattered twice, no generator (how worklog 158A measured it).**

| WITHOUT the generator, at rest: the state's light against the light scattered twice, path traced: light %; L2 % (without the reference's noise) | floats held | whole image | small patches that choose | the armrest | the armrest's patches that hold the flux alone now | the box of worklog 158A |
|---|---|---|---|---|---|---|
| present rule (mean, by area, price 4e-5) | 84,856,170 | +0.79; 11.76 (7.82) | +0.91; 15.25 (12.12) | +1.24; 14.69 (10.70) | +3.39; 14.46 (11.32) | -3.22; 14.21 (10.77) |
| present rule, seed 1 | 84,856,170 | +0.80; 11.76 (7.81) | +1.00; 15.24 (12.10) | +1.37; 14.72 (10.73) | +3.46; 14.56 (11.44) | -3.12; 14.27 (10.86) |
| 0.95 quantile, equal floats | 84,854,394 | +0.75; 11.76 (7.81) | +1.21; 15.13 (11.97) | +1.03; 14.63 (10.62) | +2.75; 14.27 (11.07) | -3.18; 14.18 (10.74) |
| worst direction, equal floats | 84,856,170 | +0.77; 11.76 (7.82) | +0.83; 15.29 (12.17) | +1.26; 14.70 (10.71) | +3.40; 14.47 (11.32) | -3.21; 14.20 (10.77) |
| mean without the area, equal floats | 84,853,284 | +0.87; 11.91 (8.05) | +1.70; 14.59 (11.28) | +0.61; 14.17 (9.96) | +1.45; 12.52 (8.71) | -3.47; 13.35 (9.62) |
| present rule, the armrest holds every direction | 85,285,074 | +0.77; 11.75 (7.81) | +0.59; 15.14 (11.98) | +0.37; 14.27 (10.11) | +0.41; 12.56 (8.76) | -4.27; 13.51 (9.84) |
| present rule at price 2e-5 | 94,459,668 | +0.84; 11.75 (7.80) | +2.18; 14.91 (11.68) | +0.28; 14.33 (10.20) | -0.00; 12.89 (9.23) | -4.44; 13.66 (10.04) |
| every direction on every patch | 138,101,760 | +0.83; 11.72 (7.76) | +1.38; 14.50 (11.16) | +0.34; 14.25 (10.08) | +0.45; 12.52 (8.69) | -4.21; 13.48 (9.80) |
| **two seeds of the present rule differ by** |  | 0.01; 0.00 (0.00) | 0.09; 0.02 (0.02) | 0.13; 0.03 (0.03) | 0.07; 0.10 (0.12) | 0.10; 0.07 (0.09) |

| WITHOUT the generator, the sofa 12 cm from its place: the state's light against the light scattered twice, path traced: light %; L2 % (without the reference's noise) | floats held | whole image | small patches that choose | the armrest | the armrest's patches that hold the flux alone now | the box of worklog 158A |
|---|---|---|---|---|---|---|
| present rule (mean, by area, price 4e-5) | 84,856,170 | +0.88; 11.78 (7.85) | +0.97; 14.93 (11.69) | +1.36; 14.54 (10.68) | +3.22; 14.00 (10.64) | -3.23; 13.93 (10.44) |
| present rule, seed 1 | 84,856,170 | +0.88; 11.79 (7.85) | +1.05; 14.91 (11.67) | +1.49; 14.56 (10.71) | +3.29; 14.08 (10.75) | -3.09; 13.96 (10.48) |
| 0.95 quantile, equal floats | 84,854,394 | +0.83; 11.78 (7.84) | +1.19; 14.79 (11.50) | +1.15; 14.49 (10.61) | +2.56; 13.82 (10.40) | -3.19; 13.90 (10.41) |
| worst direction, equal floats | 84,856,170 | +0.86; 11.79 (7.85) | +0.89; 14.96 (11.73) | +1.37; 14.55 (10.69) | +3.23; 14.00 (10.64) | -3.22; 13.93 (10.44) |
| mean without the area, equal floats | 84,853,284 | +0.95; 11.93 (8.07) | +1.59; 14.17 (10.70) | +0.78; 14.05 (10.00) | +0.95; 12.07 (7.93) | -3.55; 12.96 (9.11) |
| present rule, the armrest holds every direction | 85,285,074 | +0.86; 11.78 (7.84) | +0.59; 14.81 (11.53) | +0.47; 14.12 (10.10) | -0.05; 12.10 (7.97) | -4.33; 13.13 (9.35) |
| present rule at price 2e-5 | 94,459,668 | +0.92; 11.77 (7.82) | +2.11; 14.49 (11.12) | +0.40; 14.18 (10.18) | -0.46; 12.36 (8.37) | -4.49; 13.25 (9.52) |
| every direction on every patch | 138,101,760 | +0.91; 11.75 (7.79) | +1.31; 14.08 (10.58) | +0.46; 14.11 (10.08) | +0.01; 12.06 (7.92) | -4.27; 13.10 (9.31) |
| **two seeds of the present rule differ by** |  | 0.01; 0.00 (0.01) | 0.08; 0.01 (0.02) | 0.13; 0.02 (0.03) | 0.07; 0.09 (0.11) | 0.15; 0.03 (0.04) |

- In worklog 158A's box the present rule is 3.2 % too **dark** at rest (the sofa moved: 3.2 %), at half the price 4.4 %, with every direction 4.2 %. The 15.2 % too bright of worklog 158A is not found on the partition in force; richer forms move the box by one point, away from path tracing in its sum of light and nearer in L2.
- The mechanism that worklog 158A named is there, at a fifth of the size: the 21 patches that hold the flux alone are 3.4 % too bright at rest and 3.2 % with the sofa moved; with their richest form (every direction on the armrest's patches alone, 0.5 % more floats) they are 0.4 % too bright and 0.05 % too dark, and their L2 without the reference's noise falls from 11.3 to 8.8 % and from 10.6 to 8.0 %. Two seeds differ by 0.07 % of light and 0.12 points there.
- At equal floats: the mean without the area brings these patches to +1.5 % and +1.0 % (L2 8.7 and 7.9 %), the 0.95 quantile to +2.8 % and +2.6 % (L2 11.1 and 10.4 %), the worst case changes nothing on them.
- In this light the region of all small patches is nearer to path tracing without the area (L2 without noise 12.12 to 11.28 % at rest, 11.69 to 10.70 % moved) and a little with the quantile (11.97, 11.50 %); two seeds differ by 0.02 points. The whole image is **farther** without the area (7.82 to 8.05 %, 7.85 to 8.07 %): the large patches pay for the small ones.

**The image as it is drawn, with the generator.**

| with the generator, at rest, against path tracing: light %; L2 % (without the reference's noise) | floats held | the armrest (6,365 px) | the armrest's patches that hold the flux alone now (1,231 px) | the box of worklog 158A (2,728 px) |
|---|---|---|---|---|
| present rule (mean, by area, price 4e-5) | 84,856,170 | +0.25; 7.957 (6.448) | +2.36; 7.885 (6.326) | -1.80; 7.933 (6.477) |
| present rule, seed 1 | 84,856,170 | +0.27; 7.964 (6.457) | +2.35; 7.923 (6.374) | -1.79; 7.955 (6.504) |
| present rule, seed 2 | 84,856,170 | +0.27; 7.958 (6.450) | +2.33; 7.954 (6.412) | -1.79; 7.936 (6.480) |
| 0.95 quantile, equal floats | 84,854,394 | +0.10; 7.905 (6.384) | +1.82; 7.802 (6.223) | -1.78; 7.897 (6.434) |
| worst direction, equal floats | 84,856,170 | +0.26; 7.959 (6.451) | +2.36; 7.886 (6.328) | -1.80; 7.932 (6.476) |
| mean without the area, equal floats | 84,853,284 | +0.00; 7.995 (6.494) | +1.61; 7.967 (6.428) | -1.78; 8.022 (6.586) |
| present rule, the armrest holds every direction | 85,285,074 | -0.02; 7.983 (6.481) | +1.45; 7.888 (6.330) | -1.93; 8.006 (6.566) |
| present rule at price 2e-5 | 94,459,668 | -0.10; 7.977 (6.473) | +1.14; 7.831 (6.259) | -2.02; 7.995 (6.553) |
| every direction on every patch | 138,101,760 | -0.04; 7.990 (6.488) | +1.43; 7.885 (6.326) | -1.90; 8.005 (6.565) |
| **seeds 0, 1, 2 differ by** |  | 0.03; 0.007 (0.009) | 0.02; 0.069 (0.085) | 0.01; 0.022 (0.027) |

| with the generator, the sofa 12 cm from its place, against path tracing: light %; L2 % (without the reference's noise) | floats held | the armrest (6,765 px) | the armrest's patches that hold the flux alone now (1,327 px) | the box of worklog 158A (2,728 px) |
|---|---|---|---|---|
| present rule (mean, by area, price 4e-5) | 84,856,170 | +0.48; 8.083 (6.604) | +2.58; 7.722 (6.262) | -1.67; 7.976 (6.575) |
| present rule, seed 1 | 84,856,170 | +0.50; 8.089 (6.612) | +2.58; 7.736 (6.280) | -1.66; 7.970 (6.568) |
| present rule, seed 2 | 84,856,170 | +0.47; 8.081 (6.602) | +2.57; 7.711 (6.248) | -1.68; 7.953 (6.547) |
| 0.95 quantile, equal floats | 84,854,394 | +0.33; 8.028 (6.536) | +2.03; 7.595 (6.104) | -1.66; 7.951 (6.545) |
| worst direction, equal floats | 84,856,170 | +0.48; 8.086 (6.608) | +2.59; 7.722 (6.263) | -1.67; 7.976 (6.575) |
| mean without the area, equal floats | 84,853,284 | +0.23; 8.075 (6.594) | +1.57; 7.605 (6.117) | -1.70; 7.989 (6.590) |
| present rule, the armrest holds every direction | 85,285,074 | +0.19; 8.065 (6.583) | +1.41; 7.525 (6.017) | -1.83; 7.974 (6.572) |
| present rule at price 2e-5 | 94,459,668 | +0.12; 8.059 (6.574) | +1.10; 7.482 (5.963) | -1.91; 7.963 (6.559) |
| every direction on every patch | 138,101,760 | +0.18; 8.065 (6.583) | +1.41; 7.531 (6.025) | -1.81; 7.973 (6.572) |
| **seeds 0, 1, 2 differ by** |  | 0.03; 0.008 (0.010) | 0.01; 0.026 (0.032) | 0.01; 0.023 (0.028) |

- With the generator the armrest's 21 flux-alone patches are 2.4 % (rest) and 2.6 % (moved) too bright; with every direction on the armrest 1.5 % and 1.4 %. Their L2 moves by 0.0 and 0.2 points of 7.9 and 7.7 %; seeds differ by 0.07 and 0.03.
- Over the whole armrest (6,565 pixels) no arm changes the L2 by more than 0.06 points of 8.0 %.

### 4.3 What strays of a form, by mean, quantile and worst case (no ray)

| scene | responses that are not diffuse | forms made of them | responses whose kept forms are the mean's: by the quantile / by the worst direction | Kendall's tau of the forms' order, mean against quantile: least / median / largest | mean against worst direction | flux alone: quantile over mean / worst over mean, medians | forms by singular directions: the same | forms bin by bin: the same | forms whose worst node lies in the grazing ring (cosine below 0.25) |
|---|---|---|---|---|---|---|---|---|---|
| LR3 | 5 | 50 | 0 / 1 | 0.77 / 0.82 / 0.91 | 0.73 / 0.78 / 0.96 | 2.71 / 4.55 | 1.41 / 3.10 | 3.09 / 7.40 | 45 of 50 |
| Spaceship among pillars | 8 | 80 | 3 / 4 | 0.82 / 0.93 / 1.00 | 0.73 / 0.91 / 1.00 | 2.25 / 3.50 | 1.47 / 4.62 | 2.74 / 7.74 | 75 of 80 |
| Dining Room | 10 | 100 | 4 / 1 | 0.82 / 0.91 / 1.00 | 0.73 / 0.82 / 0.96 | 2.42 / 3.76 | 1.45 / 2.96 | 2.86 / 7.03 | 82 of 100 |

- The worst incident node is the grazing one: in 202 of 230 forms it lies in the ring of cosines below 0.25, which holds 6.25 % of even light. The worst case of a form with directions is 3 to 5 times its mean in the median (up to 15 times), the 0.95 quantile 1.7 to 1.9 times.
- The three measures order the forms nearly alike (Kendall's tau 0.73 to 1.00). What differs is which kind of form survives: forms that hold the light **bin by bin** are poor at their worst node (7 to 8 times the mean), forms by **singular directions** less so (3 to 5 times). So the quantile and the worst case drop bin-by-bin forms of 64 and 256 numbers and keep one or two singular forms that the mean leaves out (LR3's response 4: 65 and 118 numbers).
- The forms kept, response by response (forms of more numbers than the whole response are made by `shorter` and not used by the states):

| LR3: response (mean albedo) | numbers of the whole response | forms kept by the mean (numbers) | by the 0.95 quantile | by the worst direction |
|---|---|---|---|---|
| 0 (0.13) | 750 | 1, 64, 227, 256, 287, 359, 521 | 1, 64, 171, 227, 287, 359, 521 | 1, 64, 171, 227, 287, 359, 521 |
| 4 (0.97) | 288 | 1, 64, 174, 229, 256, 576, 1024 | 1, 64, 65, 118, 174, 229, 576, 1024 | 1, 64, 65, 118, 174, 229, 576, 1024 |
| 5 (0.90) | 93 | 1, 28, 48, 64, 69, 256, 576, 1024 | 1, 28, 48, 69, 576, 1024 | 1, 28, 48, 69, 576, 1024 |
| 7 (0.06) | 103 | 1, 7, 16, 31, 49, 74, 576, 1024 | 1, 7, 16, 31, 49, 74, 1024 | 1, 7, 16, 31, 49, 74, 576, 1024 |
| 8 (0.74) | 107 | 1, 7, 30, 50, 75, 256, 576, 1024 | 1, 30, 50, 75, 576, 1024 | 1, 30, 50, 75, 576, 1024 |

| Spaceship among pillars: response (mean albedo) | numbers of the whole response | forms kept by the mean (numbers) | by the 0.95 quantile | by the worst direction |
|---|---|---|---|---|
| 1 (0.51) | 649 | 1, 64, 160, 269, 385, 511 | 1, 64, 74, 160, 269, 385, 511 | 1, 64, 160, 269, 385, 511 |
| 2 (0.07) | 142 | 1, 24, 37, 51, 91, 119 | 1, 24, 37, 51, 91, 119 | 1, 24, 37, 51, 91, 119 |
| 3 (0.15) | 3136 | 1, 64, 246, 344, 467, 583 | 1, 64, 151, 246, 344, 467, 583 | 1, 64, 151, 246, 344, 467, 583 |
| 4 (0.09) | 124 | 1, 14, 26, 39, 53, 99 | 1, 14, 26, 39, 53, 99 | 1, 14, 26, 39, 53, 99 |
| 5 (0.08) | 362 | 1, 64, 117, 142, 221, 262 | 1, 64, 85, 117, 142, 221, 262 | 1, 64, 85, 117, 142, 221, 262 |
| 6 (0.11) | 111 | 1, 10, 22, 33, 49, 75, 256, 576, 1024 | 1, 10, 22, 33, 49, 75, 576, 1024 | 1, 10, 22, 33, 49, 75, 576, 1024 |
| 8 (0.05) | 122 | 1, 14, 26, 43, 62, 82, 576, 1024 | 1, 14, 26, 43, 62, 82, 1024 | 1, 14, 26, 43, 62, 82, 1024 |
| 9 (0.28) | 52 | 1, 14, 26, 39, 256, 576, 1024 | 1, 14, 26, 39, 256, 576, 1024 | 1, 14, 26, 39, 256, 576, 1024 |

| Dining Room: response (mean albedo) | numbers of the whole response | forms kept by the mean (numbers) | by the 0.95 quantile | by the worst direction |
|---|---|---|---|---|
| 0 (0.60) | 375 | 1, 60, 64, 191, 256, 276, 576, 1024 | 1, 60, 64, 113, 191, 256, 276, 1024 | 1, 60, 64, 113, 191, 276, 1024 |
| 1 (0.97) | 288 | 1, 64, 174, 229, 256, 576, 1024 | 1, 64, 118, 174, 229, 576, 1024 | 1, 64, 65, 118, 174, 229, 576, 1024 |
| 3 (0.08) | 384 | 1, 64, 117, 142, 223, 264 | 1, 64, 85, 117, 142, 223, 264 | 1, 64, 85, 117, 142, 223, 264 |
| 4 (0.98) | 3136 | 1, 64, 256, 576, 1024, 2050 | 1, 64, 256, 576, 1024, 2050 | 1, 64, 129, 256, 576, 1024, 2050 |
| 5 (0.71) | 444 | 1, 64, 178, 258, 318, 375 | 1, 64, 178, 258, 318, 375 | 1, 64, 178, 256, 258, 318, 375 |
| 6 (0.91) | 452 | 1, 64, 120, 198, 274, 333, 388 | 1, 64, 120, 198, 274, 333, 388 | 1, 64, 198, 274, 333, 388 |
| 7 (0.98) | 3136 | 1, 64, 256, 576, 1024, 2048 | 1, 64, 256, 576, 1024, 2048 | 1, 64, 129, 256, 576, 1024, 2048 |
| 8 (0.65) | 3136 | 1, 64, 238, 256, 477, 576, 737, 1007, 1282 | 1, 64, 238, 477, 737, 1007, 1282 | 1, 64, 238, 256, 477, 576, 737, 1007, 1282 |
| 9 (0.08) | 294 | 1, 54, 64, 89, 136, 177, 210 | 1, 54, 89, 136, 177, 210 | 1, 54, 89, 136, 177, 210 |
| 14 (0.49) | 419 | 1, 30, 64, 215, 256, 300, 576, 1024 | 1, 30, 64, 132, 215, 300, 1024 | 1, 30, 64, 132, 215, 300 |

### 4.4 The choice at equal floats (no ray)

| the forms by | floats held | to the present rule | price found | steps dealt after it | patches with other numbers than now (more / fewer) | gain directions / lose them | small patches with directions (of 873) | other patches with directions (of 2,568) | numbers on the small / on the others |
|---|---|---|---|---|---|---|---|---|---|
| mean (the present rule, price 4e-5) | 84,856,170 | +0 | - | - | 0 (0 / 0) | 0 / 0 | 31 | 2,568 | 3,377 / 375,147 |
| mean, by a budget of its own floats | 84,856,170 | +0 | 3.98e-05 | 0 | 0 (0 / 0) | 0 / 0 | 31 | 2,568 | 3,377 / 375,147 |
| 0.95 quantile | 84,854,394 | -1,776 | 9.78e-05 | 8 | 174 (115 / 59) | 74 / 8 | 97 | 2,568 | 5,652 / 372,864 |
| worst direction | 84,856,170 | +0 | 0.000188 | 2 | 86 (41 / 45) | 0 / 45 | 21 | 2,533 | 2,905 / 375,619 |
| mean without the area | 84,853,284 | -2,886 | 0.000121 | 351 | 1,175 (798 / 377) | 782 / 0 | 813 | 2,568 | 84,228 / 294,283 |
| 0.95 quantile without the area | 84,848,622 | -7,548 | 0.000253 | 749 | 2,400 (818 / 1,582) | 778 / 0 | 809 | 2,568 | 134,930 / 243,560 |
| worst direction without the area | 84,854,838 | -1,332 | 0.000588 | 769 | 2,413 (807 / 1,606) | 767 / 44 | 790 | 2,532 | 133,733 / 244,785 |
| mean at price 2e-5 (not equal floats) | 94,459,668 | +9,603,498 | - | - | 410 (410 / 0) | 345 / 0 | 376 | 2,568 | 32,997 / 388,786 |
| every direction (not equal floats) | 138,101,760 | +53,245,590 | - | - | 926 (926 / 0) | 842 / 0 | 873 | 2,568 | 180,502 / 407,907 |

| the forms by | floats held | to the present rule | price found | steps dealt after it | patches with other numbers than now (more / fewer) | gain directions / lose them | small patches with directions (of 452) | other patches with directions (of 114) | numbers on the small / on the others |
|---|---|---|---|---|---|---|---|---|---|
| mean (the present rule, price 4e-5) | 3,721,164 | +0 | - | - | 0 (0 / 0) | 0 / 0 | 4 | 84 | 1,088 / 8,012 |
| mean, by a budget of its own floats | 3,721,164 | +0 | 3.9e-05 | 0 | 0 (0 / 0) | 0 / 0 | 4 | 84 | 1,088 / 8,012 |
| 0.95 quantile | 3,718,944 | -2,220 | 7.43e-05 | 2 | 36 (14 / 22) | 14 / 0 | 6 | 96 | 1,152 / 7,938 |
| worst direction | 3,719,832 | -1,332 | 0.000121 | 2 | 38 (24 / 14) | 4 / 14 | 0 | 78 | 452 / 8,642 |
| mean without the area | 3,720,054 | -1,110 | 0.000594 | 25 | 163 (79 / 84) | 79 / 68 | 83 | 16 | 6,437 / 2,658 |
| 0.95 quantile without the area | 3,718,500 | -2,664 | 0.000926 | 55 | 119 (35 / 84) | 35 / 68 | 39 | 16 | 6,430 / 2,658 |
| worst direction without the area | 3,720,054 | -1,110 | 0.000764 | 25 | 163 (79 / 84) | 79 / 68 | 83 | 16 | 6,437 / 2,658 |
| mean at price 2e-5 (not equal floats) | 4,805,412 | +1,084,248 | - | - | 74 (74 / 0) | 42 / 0 | 32 | 98 | 3,064 / 10,920 |
| every direction (not equal floats) | 1,297,843,362 | +1,294,122,198 | - | - | 536 (536 / 0) | 478 / 0 | 452 | 114 | 235,112 / 20,166 |

| the forms by | floats held | to the present rule | price found | steps dealt after it | patches with other numbers than now (more / fewer) | gain directions / lose them | small patches with directions (of 1,108) | other patches with directions (of 289) | numbers on the small / on the others |
|---|---|---|---|---|---|---|---|---|---|
| mean (the present rule, price 4e-5) | 14,613,372 | +0 | - | - | 0 (0 / 0) | 0 / 0 | 24 | 273 | 2,620 / 60,496 |
| mean, by a budget of its own floats | 14,613,372 | +0 | 3.91e-05 | 0 | 0 (0 / 0) | 0 / 0 | 24 | 273 | 2,620 / 60,496 |
| 0.95 quantile | 14,607,378 | -5,994 | 0.000106 | 1 | 108 (58 / 50) | 20 / 0 | 28 | 289 | 3,088 / 60,001 |
| worst direction | 14,609,820 | -3,552 | 0.000238 | 0 | 100 (28 / 72) | 0 / 64 | 24 | 209 | 4,924 / 58,176 |
| mean without the area | 14,604,048 | -9,324 | 0.000155 | 20 | 972 (731 / 241) | 731 / 49 | 751 | 228 | 48,421 / 14,653 |
| 0.95 quantile without the area | 14,610,930 | -2,442 | 0.00062 | 481 | 705 (448 / 257) | 448 / 175 | 472 | 98 | 52,390 / 10,715 |
| worst direction without the area | 14,613,372 | +0 | 0.00117 | 334 | 641 (385 / 256) | 345 / 219 | 369 | 54 | 54,355 / 8,761 |
| mean at price 2e-5 (not equal floats) | 16,058,814 | +1,445,442 | - | - | 70 (70 / 0) | 61 / 0 | 69 | 289 | 6,351 / 63,276 |
| every direction (not equal floats) | 576,185,682 | +561,572,310 | - | - | 1,205 (1,205 / 0) | 1,100 / 0 | 1,108 | 289 | 531,511 / 137,299 |

- The quantile and the worst case move few patches (LR3 174 and 86 of 3,441 that choose; pillars 36 and 38 of 566; Dining Room 108 and 100 of 1,397). Under the worst case no more small patches hold directions than under the mean (LR3 21 against 31, pillars 0 against 4, Dining Room 24 and 24).
- The area is what keeps the small patches at the flux alone: under the present rule 31 of 873 (LR3), 4 of 452 (pillars) and 24 of 1,108 (Dining Room) small patches hold directions; without the area 813, 83 and 751. At equal floats the others pay: in LR3 377 patches hold fewer numbers, in pillars 68 of 114 larger patches lose their directions, in the Dining Room 49.

### 4.5 The images against path tracing, frame times, memory

| LR3: relative L2 % against path tracing, mean of the frames [-1, 11] (in brackets: without the reference's noise) | floats held | whole image (230,400 px) | small patches that choose (9,529 px) | patches that choose (100,389 px) | patches that do not choose (130,011 px) | blocks of 8 x 8, % | PSNR, dB | frame at 4 samples, ms | at 1 sample, ms | build, ms | torch peak, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| present rule (mean, by area, price 4e-5) | 84,856,170 | 6.064 (4.835) | 8.967 (8.012) | 9.102 (8.151) | 4.256 (2.436) | 3.315 | 32.481 | 25.45 | 24.20 | 23.35 | 8.20 |
| present rule, seed 1 | 84,856,170 | 6.064 (4.836) | 8.953 (7.996) | 9.098 (8.147) | 4.258 (2.441) | 3.313 | 32.480 | 25.44 | 24.20 | 23.35 | 8.19 |
| present rule, seed 2 | 84,856,170 | 6.063 (4.834) | 8.963 (8.007) | 9.100 (8.149) | 4.254 (2.433) | 3.315 | 32.484 | 25.39 | 24.12 | 23.28 | 8.21 |
| 0.95 quantile, equal floats | 84,854,394 | 6.063 (4.834) | 8.968 (8.013) | 9.099 (8.148) | 4.255 (2.436) | 3.315 | 32.481 | 26.29 | 25.19 | 24.27 | 8.40 |
| worst direction, equal floats | 84,856,170 | 6.068 (4.840) | 8.992 (8.040) | 9.109 (8.159) | 4.257 (2.439) | 3.321 | 32.434 | 25.68 | 24.36 | 23.55 | 8.38 |
| mean without the area, equal floats | 84,853,284 | 6.081 (4.857) | 9.192 (8.263) | 9.140 (8.194) | 4.256 (2.436) | 3.310 | 32.470 | 26.80 | 25.72 | 24.78 | 8.56 |
| present rule, the armrest holds every direction | 85,285,074 | 6.064 (4.836) | 8.958 (8.001) | 9.102 (8.151) | 4.256 (2.436) | 3.316 | 32.482 | 25.56 | 24.83 | 23.71 | 8.35 |
| present rule at price 2e-5 | 94,459,668 | 6.074 (4.847) | 9.183 (8.252) | 9.125 (8.177) | 4.254 (2.433) | 3.292 | 32.465 | 27.06 | 25.91 | 24.85 | 8.67 |
| every direction on every patch | 138,101,760 | 6.074 (4.848) | 9.218 (8.291) | 9.127 (8.179) | 4.254 (2.432) | 3.295 | 32.478 | 40.43 | 38.65 | 28.34 | 9.43 |
| **seeds 0, 1, 2 of the present rule differ by** |  | 0.0015 (0.0019) | 0.0139 (0.0155) | 0.0032 (0.0036) | 0.0047 (0.0083) | 0.003 | 0.004 | 0.06 | 0.08 | 0.07 | 0.02 |

| LR3: the present rule less the arm, L2 points (+: the arm is nearer to path tracing); against what seeds differ by | whole image | small patches that choose | patches that choose | patches that do not choose |
|---|---|---|---|---|
| 0.95 quantile, equal floats | +0.0011 against 0.0015: no | -0.0007 against 0.0139: no | +0.0024 against 0.0032: no | +0.0002 against 0.0047: no |
| worst direction, equal floats | -0.0039 against 0.0015: no | -0.0253 against 0.0139: no | -0.0072 against 0.0032: no | -0.0017 against 0.0047: no |
| mean without the area, equal floats | -0.0168 against 0.0015: no | -0.2255 against 0.0139: no | -0.0387 against 0.0032: no | -0.0001 against 0.0047: no |
| present rule, the armrest holds every direction | -0.0001 against 0.0015: no | +0.0093 against 0.0139: no | -0.0002 against 0.0032: no | +0.0000 against 0.0047: no |
| present rule at price 2e-5 | -0.0093 against 0.0015: no | -0.2157 against 0.0139: no | -0.0231 against 0.0032: no | +0.0014 against 0.0047: no |
| every direction on every patch | -0.0099 against 0.0015: no | -0.2506 against 0.0139: no | -0.0250 against 0.0032: no | +0.0019 against 0.0047: no |

| Spaceship among pillars: relative L2 % against path tracing, mean of the frames [0, 16, 32] | floats held | whole image (230,400 px) | small patches that choose (990 px) | patches that choose (1,383 px) | patches that do not choose (229,017 px) | blocks of 8 x 8, % | PSNR, dB | frame at 4 samples, ms | at 1 sample, ms | build, ms | torch peak, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| present rule (mean, by area, price 4e-5) | 3,721,164 | 2.320 | 39.301 | 34.830 | 1.913 | 1.021 | 44.047 | 22.42 | 20.75 | 19.52 | 6.18 |
| present rule, seed 1 | 3,721,164 | 2.087 | 26.125 | 24.172 | 1.858 | 1.026 | 44.302 | 22.41 | 20.59 | 19.67 | 6.21 |
| present rule, seed 2 | 3,721,164 | 2.423 | 46.035 | 40.556 | 1.919 | 1.050 | 43.932 | 22.42 | 20.60 | 19.65 | 6.23 |
| 0.95 quantile, equal floats | 3,718,944 | 2.319 | 39.301 | 34.830 | 1.912 | 1.019 | 44.064 | 22.88 | 21.19 | 20.16 | 6.28 |
| worst direction, equal floats | 3,719,832 | 2.317 | 39.299 | 34.745 | 1.911 | 1.019 | 44.076 | 22.56 | 20.65 | 19.80 | 6.28 |
| mean without the area, equal floats | 3,720,054 | 2.316 | 39.187 | 34.731 | 1.913 | 1.016 | 43.994 | 21.77 | 19.88 | 19.22 | 6.18 |
| present rule at price 2e-5 | 4,805,412 | 2.320 | 39.304 | 34.831 | 1.912 | 1.019 | 44.054 | 23.79 | 22.13 | 20.77 | 6.40 |
| **seeds 0, 1, 2 of the present rule differ by** |  | 0.3360 | 19.9102 | 16.3842 | 0.0617 | 0.029 | 0.370 | 0.01 | 0.16 | 0.16 | 0.05 |

| Spaceship among pillars: the present rule less the arm, L2 points (+: the arm is nearer to path tracing); against what seeds differ by | whole image | small patches that choose | patches that choose | patches that do not choose |
|---|---|---|---|---|
| 0.95 quantile, equal floats | +0.0005 against 0.3360: no | -0.0000 against 19.9102: no | +0.0000 against 16.3842: no | +0.0006 against 0.0617: no |
| worst direction, equal floats | +0.0029 against 0.3360: no | +0.0027 against 19.9102: no | +0.0846 against 16.3842: no | +0.0017 against 0.0617: no |
| mean without the area, equal floats | +0.0035 against 0.3360: no | +0.1140 against 19.9102: no | +0.0987 against 16.3842: no | -0.0001 against 0.0617: no |
| present rule at price 2e-5 | +0.0003 against 0.3360: no | -0.0030 against 19.9102: no | -0.0017 against 16.3842: no | +0.0005 against 0.0617: no |

| Dining Room: relative L2 % against path tracing, mean of the frames [0, 16, 32] | floats held | whole image (262,144 px) | small patches that choose (2,633 px) | patches that choose (13,929 px) | patches that do not choose (248,214 px) | blocks of 8 x 8, % | PSNR, dB | frame at 4 samples, ms | at 1 sample, ms | build, ms | torch peak, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| present rule (mean, by area, price 4e-5) | 14,613,372 | 5.773 | 11.836 | 8.695 | 2.970 | 2.640 | 40.980 | 13.65 | 13.01 | 12.01 | 4.06 |
| present rule, seed 1 | 14,613,372 | 5.578 | 11.382 | 8.286 | 3.076 | 2.632 | 40.954 | 13.67 | 12.94 | 12.06 | 4.08 |
| present rule, seed 2 | 14,613,372 | 5.373 | 10.821 | 7.912 | 3.054 | 2.602 | 40.957 | 13.67 | 12.95 | 11.82 | 4.10 |
| 0.95 quantile, equal floats | 14,607,378 | 5.786 | 11.855 | 8.719 | 2.970 | 2.658 | 40.979 | 15.72 | 15.61 | 14.59 | 4.36 |
| worst direction, equal floats | 14,609,820 | 5.844 | 12.055 | 8.826 | 2.968 | 2.709 | 40.942 | 14.04 | 13.90 | 12.86 | 4.24 |
| mean without the area, equal floats | 14,604,048 | 5.809 | 11.936 | 8.759 | 2.970 | 2.655 | 40.876 | 14.45 | 13.49 | 12.78 | 4.59 |
| present rule at price 2e-5 | 16,058,814 | 5.812 | 11.954 | 8.766 | 2.969 | 2.692 | 40.993 | 14.56 | 14.33 | 14.09 | 4.36 |
| every direction on every patch | 576,185,682 | 5.837 | 12.042 | 8.819 | 2.954 | 2.680 | 41.032 | 70.83 | 69.90 | 48.96 | 10.54 |
| **seeds 0, 1, 2 of the present rule differ by** |  | 0.3996 | 1.0151 | 0.7835 | 0.1062 | 0.038 | 0.026 | 0.02 | 0.06 | 0.23 | 0.05 |

| Dining Room: the present rule less the arm, L2 points (+: the arm is nearer to path tracing); against what seeds differ by | whole image | small patches that choose | patches that choose | patches that do not choose |
|---|---|---|---|---|
| 0.95 quantile, equal floats | -0.0128 against 0.3996: no | -0.0195 against 1.0151: no | -0.0235 against 0.7835: no | +0.0001 against 0.1062: no |
| worst direction, equal floats | -0.0714 against 0.3996: no | -0.2195 against 1.0151: no | -0.1306 against 0.7835: no | +0.0011 against 0.1062: no |
| mean without the area, equal floats | -0.0358 against 0.3996: no | -0.0997 against 1.0151: no | -0.0643 against 0.7835: no | -0.0002 against 0.1062: no |
| present rule at price 2e-5 | -0.0389 against 0.3996: no | -0.1178 against 1.0151: no | -0.0706 against 0.7835: no | +0.0002 against 0.1062: no |
| every direction on every patch | -0.0636 against 0.3996: no | -0.2061 against 1.0151: no | -0.1239 against 0.7835: no | +0.0160 against 0.1062: no |

- **No arm is nearer to path tracing than the present rule by more than seeds differ**, in the whole image or in the region of the small patches, in any of the three scenes.
- LR3, where seeds differ least (0.0015 points in the whole image, 0.014 on the small patches): the quantile is within the seeds in both regions; the worst case is farther by 0.004 and 0.025 points; the mean without the area is farther by 0.017 and 0.23 points, and so are half the price (0.22 on the small patches) and every direction on every patch (0.25), which hold 11 % and 63 % more floats. Richer forms on the small patches make LR3's drawn image there worse against path tracing, while section 4.2 shows them better in the light scattered twice alone.
- Dining Room: every arm is farther than the present rule, inside the seeds' spread; so is every direction on every patch (576 M floats, 70.8 ms).
- Spaceship among pillars: all arms within 0.004 points in the whole image; the patches that choose cover 1,383 pixels, and seeds differ by 16 to 20 points of L2 there.
- Among our own (the tables of `evaluation/171/index.html`): an arm's image differs from the present rule's by 0.03 to 0.7 % (L2) in the whole image, where two seeds of the present rule differ by 1.4 % (LR3), 2.7 to 2.9 % (pillars) and 3.3 to 3.5 % (Dining Room).
- **Frame times** (state build and image, no Reconstructor; 4 samples / 1 sample; beside what the three seeds of the present rule differ by):

| scene | present rule, ms | seeds differ by | 0.95 quantile | worst direction | mean without the area |
|---|---|---|---|---|---|
| LR3 | 25.45 / 24.20 | 0.06 / 0.08 | 26.29 / 25.19 | 25.68 / 24.36 | 26.80 / 25.72 |
| Spaceship among pillars | 22.42 / 20.75 | 0.01 / 0.16 | 22.88 / 21.19 | 22.56 / 20.65 | 21.77 / 19.88 |
| Dining Room | 13.65 / 13.01 | 0.02 / 0.06 | 15.72 / 15.61 | 14.04 / 13.90 | 14.45 / 13.49 |

  At equal floats the quantile is slower in every scene (0.4 to 2.6 ms), the worst case equal or slower (up to 0.9 ms), the mean without the area slower in LR3 (1.4 / 1.5 ms) and the Dining Room (0.8 / 0.5 ms) and faster among the pillars (0.65 / 0.87 ms). The time follows the number of different forms the states are built in (Dining Room: 2 parts under the present rule, 7 under the quantile; pillars: 6 under the present rule, 3 without the area), as worklog 164 section 4.3 recorded, not the floats. The peak memory of torch moves by at most 0.6 GB (tables).

### 4.6 Beside the condition: the arms on the same random numbers, three seeds

The three arms were drawn at the seeds 1 and 2 as well (launch C), so that every arm stands beside the present rule on the same random numbers three times. What is left of the seeds is then small: the three gains of an arm differ by 0.0000 to 0.016 points in the whole image. The arms of the seeds 1 and 2 were drawn in launch C, their partners (the present rule at those seeds) in the launches A and B; for the Dining Room and the Spaceship the checkout's `coflo/` had been changed by others in between (the "Code" line of the head). The last column is the check that was at hand: the arm's image is as far from its partner's at the seeds 1 and 2 as at seed 0, where both were drawn on the same code in one launch (for instance 0.0313, 0.0314, 0.0316 % for the quantile among the pillars, where two seeds of one rule differ by 2.7 %).

| LR3, beside the condition: the present rule less the arm on the same random numbers, seeds 0; 1; 2 (L2 points, + nearer) | whole image | small patches that choose | patches that choose | patches that do not choose | frame at 4 samples, arm less present, ms | at 1 sample | build | the arm's image to the present rule's at the same seed, L2 % of the whole image |
|---|---|---|---|---|---|---|---|---|
| 0.95 quantile, equal floats | +0.0011; +0.0014; +0.0018 (one sign) | -0.0007; +0.0012; +0.0047 | +0.0024; +0.0031; +0.0041 (one sign) | +0.0002; +0.0002; +0.0001 (one sign) | +0.84; +0.91; +0.86 | +0.99; +1.12; +1.01 | +0.92; +0.80; +0.89 | 0.2629; 0.2628; 0.2647 |
| worst direction, equal floats | -0.0039; -0.0039; -0.0039 (one sign) | -0.0253; -0.0252; -0.0248 (one sign) | -0.0072; -0.0073; -0.0071 (one sign) | -0.0017; -0.0016; -0.0017 (one sign) | +0.23; +0.05; +0.14 | +0.16; +0.08; +0.15 | +0.20; +0.11; +0.17 | 0.2506; 0.2504; 0.2509 |
| mean without the area, equal floats | -0.0168; -0.0168; -0.0152 (one sign) | -0.2255; -0.2292; -0.2158 (one sign) | -0.0387; -0.0386; -0.0350 (one sign) | -0.0001; -0.0001; +0.0000 | +1.35; +1.27; +1.36 | +1.52; +1.47; +1.52 | +1.43; +1.45; +1.46 | 0.6962; 0.6962; 0.6976 |

| Spaceship among pillars, beside the condition: the present rule less the arm on the same random numbers, seeds 0; 1; 2 (L2 points, + nearer) | whole image | small patches that choose | patches that choose | patches that do not choose | frame at 4 samples, arm less present, ms | at 1 sample | build | the arm's image to the present rule's at the same seed, L2 % of the whole image |
|---|---|---|---|---|---|---|---|---|
| 0.95 quantile, equal floats | +0.0005; +0.0008; +0.0007 (one sign) | -0.0000; +0.0003; +0.0006 | +0.0000; -0.0002; +0.0005 | +0.0006; +0.0008; +0.0008 (one sign) | +0.46; +0.46; +0.36 | +0.44; +0.38; +0.81 | +0.64; +0.56; +0.27 | 0.0313; 0.0314; 0.0316 |
| worst direction, equal floats | +0.0029; +0.0036; +0.0025 (one sign) | +0.0027; +0.0040; +0.0022 (one sign) | +0.0846; +0.1237; +0.0546 (one sign) | +0.0017; +0.0019; +0.0020 (one sign) | +0.14; +0.01; +0.08 | -0.10; +0.13; +0.38 | +0.28; -0.10; +0.12 | 0.0896; 0.0855; 0.0881 |
| mean without the area, equal floats | +0.0035; -0.0069; -0.0039 | +0.1140; -0.1472; +0.0778 | +0.0987; -0.1161; +0.0654 | -0.0001; -0.0034; -0.0046 (one sign) | -0.65; -0.78; -0.76 | -0.87; -0.58; -0.63 | -0.29; -0.56; -0.44 | 0.1863; 0.2009; 0.2000 |

| Dining Room, beside the condition: the present rule less the arm on the same random numbers, seeds 0; 1; 2 (L2 points, + nearer) | whole image | small patches that choose | patches that choose | patches that do not choose | frame at 4 samples, arm less present, ms | at 1 sample | build | the arm's image to the present rule's at the same seed, L2 % of the whole image |
|---|---|---|---|---|---|---|---|---|
| 0.95 quantile, equal floats | -0.0128; -0.0152; -0.0149 (one sign) | -0.0195; -0.0200; -0.0202 (one sign) | -0.0235; -0.0279; -0.0279 (one sign) | +0.0001; -0.0003; +0.0002 | +2.07; +2.20; +2.15 | +2.60; +2.66; +2.82 | +2.58; +2.73; +3.20 | 0.1502; 0.1506; 0.1491 |
| worst direction, equal floats | -0.0714; -0.0759; -0.0797 (one sign) | -0.2195; -0.2391; -0.2412 (one sign) | -0.1306; -0.1394; -0.1464 (one sign) | +0.0011; -0.0008; -0.0024 | +0.39; +0.46; +0.39 | +0.90; +1.18; +1.04 | +0.85; +1.01; +0.89 | 0.5352; 0.5080; 0.5541 |
| mean without the area, equal floats | -0.0358; -0.0259; -0.0197 (one sign) | -0.0997; -0.0563; -0.0431 (one sign) | -0.0643; -0.0477; -0.0363 (one sign) | -0.0002; +0.0010; +0.0010 | +0.80; +0.78; +0.83 | +0.48; +0.86; +0.69 | +0.77; +0.64; +0.96 | 0.5634; 0.5448; 0.5464 |

- **0.95 quantile:** nearer in LR3's whole image at all three seeds, by 0.001 to 0.002 points of 6.06 % (some 0.03 % of the error), and among the pillars by under 0.001 of 2.3 %; farther in the Dining Room at all three seeds, by 0.013 to 0.015 points of 5.8 %. On the small patches: no one sign in LR3 and among the pillars, farther in the Dining Room (0.02). It costs 0.84 to 0.91 ms (LR3), 0.36 to 0.46 ms (pillars) and 2.1 to 2.2 ms (Dining Room) a frame at 4 samples.
- **Worst direction:** farther in LR3 (0.004 whole image, 0.025 small patches) and the Dining Room (0.07 to 0.08; 0.22 to 0.24) at all three seeds; nearer among the pillars at all three seeds, by 0.003 points of 2.3 % in the whole image and 0.05 to 0.12 points of some 35 % on the patches that choose.
- **Mean without the area:** farther in LR3 (0.015 to 0.017; 0.22 to 0.23 on the small patches) and the Dining Room (0.02 to 0.04; 0.04 to 0.10) at all three seeds; no one sign among the pillars. Among the pillars it is faster at all three seeds (0.65 to 0.78 ms at 4 samples, 0.58 to 0.87 ms at 1), in LR3 and the Dining Room slower (1.3 to 1.4 ms; 0.8 ms).
- No arm is nearer in all three scenes. The largest gain of any arm in a whole image is 0.004 points of L2; the largest loss 0.08.

## 5. Verdict by the stated rule

**"The rule's measure is a defect" is rejected** by the condition of section 1: at equal floats held, neither the 0.95 quantile nor the worst case over the incident directions nor the mean without the area weight is nearer to path tracing than the present rule by more than seeds differ, in the whole image or in the region of the small patches, in LR3, the Spaceship among pillars or the Dining Room. On the same random numbers (section 4.6, beside the condition) no arm is nearer in all three scenes, and no gain in a whole image is above 0.004 points of L2. By the owner's rule for treatments that path tracing does not tell apart, the faster one stays: the present rule is the faster one in LR3 and the Dining Room against all three arms; among the pillars the arm without the area is faster by 0.65 ms at 4 samples and 0.87 ms at 1.

Given apart, as stated before (it does not enter the condition): on LR3's armrest the quantile is nearer than seeds differ, by 0.05 points of 8.0 % over the armrest and 0.10 of 7.8 % on its 21 flux-alone patches; every direction on the armrest's patches by 0.10 on those patches and not over the armrest.

Claim C10 (worklog 164 section 3): the numbers 15.2 % and 0.4 % do not hold on the partition in force. In the same light and the same box the present rule is 3.2 % too dark; the armrest's flux-alone patches are 3.4 % too bright and right (0.4 %) with their richest form.

## 6. Own assessment (not a verdict)

- Both suspicions of worklog 164 are true of the measure and neither shows in the drawn image. (a) The mean does hide the grazing directions: a form's worst node is 3 to 5 times its mean and almost always in the grazing ring. But that ring holds 6 % of even light, the three measures order the forms nearly alike, and the choice moves on 2 to 8 % of the patches that choose. (b) The area does keep small patches at the flux alone, and in LR3's light scattered twice that costs the armrest's such patches 3 % of their light and all small patches about one point of L2. Removing the area at equal floats takes the numbers from the large patches, and the whole image is then worse in that same light.
- The physical control and the drawn image disagree in LR3's small patches: richer forms are nearer to path tracing in the light scattered twice and farther with the generator, also at more floats (half the price, every direction). The generator's weights were made with the present rule's forms; whether that is the cause was not measured.
- The armrest of worklog 158A was read as evidence that the price or the area term is wrong. On the partition in force the effect on its flux-alone patches is 3 % in the light scattered twice and 1 % in the drawn image.

## 7. Limits, and what was not done

- The arms were drawn with generators that were trained with the present rule's forms (LR3: worklog 140D; pillars: 140E; Dining Room: 141B). Nothing was retrained (not allowed here). An arm that changes forms is therefore measured with weights made for other forms; the control without a generator was made in LR3 alone and for the light scattered twice alone.
- The arms at the seeds 1 and 2 of the Dining Room and the Spaceship (launch C, beside the condition) were drawn on a `coflo/` that others had changed after their partners were drawn (see "Code" above and section 4.6). Their images stand as near to their partners as at seed 0, so no effect is seen; it was not shown to the bit. Nothing of sections 4.1 to 4.5 is touched by it.
- The seeds' spread is large in the Spaceship and the Dining Room (0.34 and 0.40 points in the whole image; 20 and 1.0 in the small patches): the images of 256 samples still carry noise (two seeds differ by 2.7 to 3.5 % among themselves). The condition is therefore a weak test there; section 4.6 is the sharper look and does not decide.
- The small patches that choose cover few pixels: 9,529 (LR3), 990 (pillars), 2,633 (Dining Room).
- LR3's references hold noise (halves of 1,024 samples differ by 7.3 %); the plain L2 holds it equally in every arm; the L2 without it is beside every number.
- An incident node is a hat of the response's own lattice (49 nodes a ring and sector), no single direction: what is narrower than the lattice is not seen by any of the three measures. The quantile is taken by projected solid angle.
- The candidate forms are those that `lobes.shorter` makes. No form was built **for** a worst case (for instance one that keeps the grazing ring apart), and no bound on the local error (the reviewer's third element, worklog 164 section 4.3) was built or measured.
- Analytic surfaces take one form a surface as before. Chain surfaces hold the flux alone whatever the measure.
- Frame times are of one launch each, without the Reconstructor; an arm's place in its process can move its time and memory (worklog 170).
- Not measured: BMW27, Lego, the Spaceship's other two scenes; the 0.95 quantile and the worst case without the area as images (their forms are in the tables of section 4.4's source, `forms_*.json`); other quantiles than 0.95; the sealed benchmark motions (not to be tuned on).
- 0.25 of the nominal area ("small"), the armrest's box and 0.95 are values of this analysis; none is in `coflo/`.

## 8. What adoption would need (not done, not asked for by the result)

None of the arms is proposed. Were a measure to become an option: `coflo/transport/lobes.py`, `shorter(operator, tolerances, hats)`: its inner `strayed(held, basis)` returns the mean over the incident nodes (the line with `(by_bin.abs().sum((1, 2)) * m_in).sum(1)`); a further argument `statistic="mean"` would keep the values by node and reduce them as `lib171.statistic` does. `coflo/transport/split_states.py`, `SplitResponse.__init__` (the call `shorter(rotation[g])` in `shorter_forms`) and `coflo/rendering/first_hit.py`, `FirstHitRenderer.__init__` (the call of `SplitResponse`) would pass it on. Without the area: `worth` and `within` read `carrier.patch_area[patches] / nominal`; an argument `area=True` would put 1 in its place. The defaults would reproduce today's forms to the bit, as the checks of section 4.1 show for the stand-ins.

## 9. Files

- `experiments/coflo171/`: `lib171.py` (the measures, the scenes, the references), `forms.py`, `arms.py`, `armrest.py`, `tables.py` (every number, `results/coflo171/tables.json`), `worklog_tables.py` (this worklog's tables), `report171.py`, `run.sh`, `steps.sh` (several steps in one hold of the lock).
- `results/coflo171/`: `PROGRESS.md`; `forms_<scene>.json/.npz`; `arms_<scene>.json`, `arms_<scene>_<arm>.npz`, `arms_<scene>_maps.npz`, `arms_lr3_reference.npz`; `lr3_armrest.npy`; `tables.json`; the logs `forms_third_attempt.log`, `all_a.log`, `all_b.log`, `all_c.log`, `tables.log`.
- `evaluation/171/`: 13 figures, `index.html`, `index.pdf`, `summary.json` (every number of this worklog), `manifest.json`.
