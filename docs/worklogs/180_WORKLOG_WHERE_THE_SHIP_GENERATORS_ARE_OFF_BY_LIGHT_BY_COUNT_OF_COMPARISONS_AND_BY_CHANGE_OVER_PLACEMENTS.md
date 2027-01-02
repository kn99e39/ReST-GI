# WL180 — Where the ship generators are off: by light, by count of comparisons, by change over placements

Append-only record. A new number: item A7 of the owner's directive (`evaluation/164/sources/00_directive.txt`) and the diagnosis that worklog 164 (section A7, section 10: "ship's error by the variables of A7") left open because the records were on LabServer69. The owner classifies.

- Date: 2027-01-03, 00:39 to 01:20 (system clock). Machine: the local PC only (RTX 5080 16 GB), environment `external/8dna26/.venv-cu128`. GPU: about 3 minutes in one hold of the lock (`results/coflo150a/gpu.sh`); the rest on the host.
- Authority: the owner, 2027-01-02 about 20:25: "A7에 대해선 69번 서버 레코드는 로컬에 다운로드 받으면 되잖아. 서버 간 파일 전송이 정책 때문에 막혀서 못한 것이라면 내가 명시 승인한다. 그 작업이 끝난 이후에 다루도록 해."
- **What kind of progress this is:** a measurement on existing weights and records. No training, no change of `coflo/`, no default. It concerns how the learned Global factors were trained, not the runtime and not which factors an edit keeps.
- Code: `d1685e08` (Canonical_CoFLO, local; not pushed at the time). Weights: `results/coflo140e/trained/{original,pillars,floor}_many_1.pt` (worklog 140E; on the partition in force, 4,516 / 8,228 / 8,228 patches). Carriers: `results/coflo140e/kept`.
- Records: the light of worklog 140E, copied from LabServer69 `~/rest_coflo140/dev/at140e/light` to `results/coflo140e/from69/light` (42 GB: 1,500 placements, 8 held records with two halves and 64 records of the rest pose a scene; ssh and tar, 2027-01-02 20:30 to 23:04 with two interruptions when the PC stopped; file counts equal, sha256 of a sample of 36 files equal: `results/coflo140e/from69/sha_check.txt`).
- Evaluation: `evaluation/180/`. Scripts: `experiments/coflo180/`. Raw data: `results/coflo180/` (not tracked).

## 1. The question

In the training of these generators (140E: `shares=(0.95, 8)`, 4 steps a record, 6,000 steps, so every record is visited once) a step compares the patches that hold 95 % of the record's light and one of 8 random groups of the others, which counts 8 times. The summed weight of a patch is the same for all; the number of direct comparisons is not: 4 a visit for a patch in the bright set, 0.5 for another. The directive (A7) asks whether that leaves the patches that are seldom compared badly trained. Worklog 164 found the errors to "move against the light" and named what had to be kept apart: the number of comparisons, the light of the target, its noise, the kind of surface and response, the change under edits.

## 2. Stated before the numbers

`results/coflo180/PROTOCOL_BEFORE_NUMBERS.md` (written 00:39; its first writing gave the time as 00:55 by mistake, corrected in the file). In short:

- f of a patch: the share of the 1,500 placements in which it is among the patches that hold 95 % of the light (order and count as `coflo.training.global_training.StepShares` takes them).
- Error of a set of patches: sqrt(sum (x - A)(x - B) / sum A B) over the set, the colours and the 8 held records; x the flux of S E that the generator predicts, A and B the two halves of the target. Free of the targets' noise in expectation, as the check of `experiments/coflo140e/train.py`. Its spread: the standard error of the 8 per-record values.
- **Rule (mine; worklog 164 states none).** "The error follows how often a patch was compared" is NOT supported if, inside strata of equal surface class and equal quartile of the mean flux that hold at least 8 patches with f = 1 and 8 with f < 0.5, the seldom-compared ones have the higher error in fewer than half of the strata, or by less than the spread of that difference over the held records. It IS supported if they are higher in more than three quarters of such strata beyond that spread. Between: not decided.
- Beside the rule, not deciding: the error by class, by flux, by the spread of the flux over placements, by the form of the state, and a regression of a patch's log error on all of them.

## 3. How it was measured

- `light.py` (host): over the 1,500 records of a scene the mean and the spread of every patch's target flux and f.
- `held.py` (GPU): the scene as the training had it (`experiments/coflo140e/ships.py`, `train.py`'s `Records`), the generator on the 8 held placements: x, A, B per patch, and what each patch is. The check of the training is printed beside and agrees with the weights' own record (all surfaces: 18.6 / 9.1 / 2.8 % there, 19.7 / 9.4 / 2.8 % here as pooled values).
- `table.py` (host): the tables and the rule. `report180.py`: figures and the package.

## 4. Results

Bright set: 884 of 4,516 patches in the mean (original), 3,012 of 8,228 (pillars), 2,197 of 8,228 (floor). Always in it: 623 / 2,851 / 1,281 patches; never: 2,594 / 4,579 / 5,363. The tables are of the surfaces (the canopy's boundary, which holds E and not S E, is given apart).

**By how often a patch was compared** (error %, its spread over the records; noise of the targets' mean %; share of the light %):

| | original | pillars | floor of 0.5 |
| --- | --- | --- | --- |
| never (f = 0) | 52.0 +- 0.9; noise 12.2; light 1.1 | 22.0 +- 0.2; 8.8; 2.9 | 13.8 +- 0.1; 5.7; 2.6 |
| seldom (0 < f < 0.5) | 28.0 +- 0.4; 14.6; 4.4 | 25.2 +- 0.7; 13.7; 2.3 | 5.1 +- 0.1; 4.0; 2.4 |
| often (0.5 <= f < 1) | 19.2 +- 0.8; 10.3; 5.2 | 17.5 +- 0.9; 8.6; 1.7 | 3.5 +- 0.1; 3.8; 4.6 |
| always (f = 1) | **19.7 +- 4.4**; 1.3; 59.2 | 9.3 +- 0.8; 1.2; 83.6 | 2.8 +- 0.3; 0.6; 89.1 |

**By surface class** (error %, spread; share of the light %; mean f):

| | original | pillars | floor of 0.5 |
| --- | --- | --- | --- |
| ship, read by the camera | 12.4 +- 1.3; 3.9; 0.10 | 12.4 +- 1.6; 1.3; 0.05 | 22.7 +- 1.0; 0.16; 0.02 |
| ship, chain surfaces | 16.3 +- 0.4; 17.6; 0.11 | 17.1 +- 0.4; 6.9; 0.07 | 24.1 +- 0.7; 1.1; 0.01 |
| ground and backdrop | **19.9 +- 4.6**; 48.4; 0.51 | 9.7 +- 0.8; 25.1; 0.44 | 2.8 +- 0.3; 84.2; 0.53 |
| pillars | - | 2.9 +- 0.1; 57.2; 0.62 | 3.3 +- 0.1; 13.2; 0.44 |
| canopy boundary (E) | 6.5 +- 0.7; 30.1; 0.77 | 7.9 +- 0.7; 9.5; 0.94 | 11.3 +- 0.4; 1.4; 0.86 |

**By the spread of a patch's flux over the placements, over its mean** (quartiles; error %, spread; share of the light %):

| | original | pillars | floor of 0.5 |
| --- | --- | --- | --- |
| quartile 1 (light changes least) | 7.4 +- 0.2; 52.9 | 3.0 +- 0.1; 49.3 | 1.6 +- 0.1; 83.3 |
| quartile 2 | 25.9 +- 5.8; 9.2 | 4.8 +- 0.1; 26.1 | 4.1 +- 0.5; 14.2 |
| quartile 3 | 19.7 +- 5.2; 7.8 | 10.0 +- 0.9; 14.9 | 18.1 +- 0.6; 1.1 |
| quartile 4 (changes most; nearly no light) | 120 +- 28; 0.05 | 121 +- 4; 0.16 | 500 +- 34; 0.02 |

By quartile of the mean flux the error falls from 680 to 2,000 % in the darkest quarter (0.00 to 0.03 % of the light; the targets' noise there is 65 to 110 %) to 19.7 / 9.4 / 2.8 % in the brightest. Patches whose states hold directions (88 in every scene, 0.1 to 2.8 % of the light): 11.8 / 11.9 / 21.6 %.

**The stated rule.** Strata of equal class and flux quartile with both kinds:

| scene, class, quartile | always compared: patches, error %, mean flux | seldom: patches, error %, mean flux | seldom - always, points | spread |
| --- | --- | --- | --- | --- |
| original: ship read, q4 | 23, 11.8, 3.1e-3 | 33, 28.0, 2.8e-4 | +16.2 | 1.9 |
| original: ship chain, q4 | 142, 15.3, 1.8e-3 | 269, 26.6, 2.6e-4 | +11.3 | 0.6 |
| pillars: ship chain, q3 | 65, 16.7, 2.3e-3 | 616, 26.9, 5.1e-4 | +10.1 | 0.5 |
| pillars: ground and backdrop, q3 | 118, 4.9, 1.9e-3 | 63, 6.4, 8.7e-4 | +1.5 | 0.2 |
| pillars: pillars, q3 | 562, 2.9, 2.5e-3 | 396, 3.2, 2.7e-4 | +0.3 | 2.3 |

Original: 2 of 2 strata beyond the spread: **supported** by the rule. Pillars: 2 of 3: **not decided**. Floor of 0.5: no stratum holds both kinds: **the rule says nothing there**.

**All at once** (log error of a patch on standardised variables; beside the rule). Coefficient with the others in, and the correlation alone:

| | original | pillars | floor of 0.5 |
| --- | --- | --- | --- |
| compared (f) | +0.12 (alone -0.36) | +0.21 (-0.33) | +0.10 (-0.30) |
| log mean flux | -0.80 (-0.53) | -0.82 (-0.47) | -1.01 (-0.54) |
| log noise of the target | -0.48 (+0.38) | -0.80 (+0.39) | -0.85 (+0.43) |
| spread over placements | +0.23 (+0.46) | +0.28 (+0.47) | +0.28 (+0.48) |
| ship, read by the camera | +0.24 | +0.33 | +0.12 |
| ship, chain surfaces | +0.36 | +0.68 | +0.27 |
| R^2 | 0.35 | 0.42 | 0.50 |

## 5. Verdict against the stated rule

Original: supported. Pillars: not decided. Floor of 0.5: not readable. So the rule as written does not give one answer over the three scenes.

What limits even the "supported": inside the strata the two kinds are not alike in light. The always-compared patches of a stratum are 2 to 11 times brighter than the seldom-compared ones (the quartiles of the flux are wide: the brightest quarter holds 67 to 93 % of the light), and the seldom-compared ones have targets 1.7 to 3.2 times as noisy. How often a patch is compared is nearly a function of its light, which is what the rule of the training makes it; these records cannot take the two apart. With the flux in the regression the count of comparisons has no coefficient of the sign the hypothesis needs (+0.10 to +0.21 where it would be negative); alone it has (-0.30 to -0.36).

## 6. What the numbers say beside the rule

- The largest error that carries light is not on seldom-compared patches. In the original scene the patches compared at **every** step are 19.7 % off (59 % of the light), the ground and backdrop 19.9 % (48 % of the light), with a spread of 4.4 to 4.6 points between the held placements; the targets' noise there is 1.1 to 1.3 %. Comparing more often cannot be what is missing there.
- The error follows how much a patch's light changes with the placement: 7.4 / 3.0 / 1.6 % in the quarter whose light changes least, 20 to 26 % (original), 10 % (pillars), 18 % (floor) where it changes much and light is still there. These are the patches in the ship's shadow and beside it.
- The ship's own error rises as its share of the light falls (12.4, 12.4, 22.7 % at 3.9, 1.3, 0.16 % of the light; chain surfaces 16.3, 17.1, 24.1 %), and the ground's falls as its share rises (19.9, 9.7, 2.8 %). This is worklog 164's "the errors move against the light", now per class and with the noise beside it.
- The patches that are never compared directly are 52 / 22 / 14 % off and hold 1.1 / 2.9 / 2.6 % of the light; their targets' noise is 6 to 12 %.

## 7. Limits

- One set of weights a scene, one seed; 8 held placements. No training was made, so nothing here shows what another share, another number of groups or another weighting would do (worklog 164: that needs trainings, class D4).
- f and the light cannot be separated on these records (section 5). The strata of the rule were too coarse for it; finer strata would hold too few patches of both kinds.
- The error is of the flux per patch of S E (of E on the canopy), not of the image. Worklogs 140E and 162 have the images.
- The regression explains 35 to 50 % of the variance of the patches' log error; its coefficients are descriptions, not causes, and flux and noise are collinear (the sign of the noise's coefficient turns when the flux is in).
- The Dining Room, LR3 and BMW27 were not looked at: their records are not at hand here (deleted on the owner's order of 2026-12-30, or never copied).
- The copy of the records was interrupted twice by the stops of the PC; the last part was taken again in full, and the sample of checksums was taken after that.

## 8. My own reading (apart from the verdict)

The hypothesis of A7 names the wrong variable for the error that matters. Where most of the light is, every patch is compared at every step and the generator is still 20 % off in the original scene, on the ground whose light the ship's placement changes. What the records tie the error to is the light of a patch, its class, and how much its light moves with the placement. Whether weighting by light causes the ship's higher error at small shares of the light cannot be read from records; it is consistent with them.
