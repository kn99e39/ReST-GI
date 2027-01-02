# WL175 — The token rule is far from an oracle in E, and the image hardly shows it

Append-only record. A new number: the evidence that worklog 164 (section 4.2, B3, and section 10: "all anew / present rule / oracle on BMW27 or LR3") left open for the rule by which the learned factors are kept through an edit. The owner classifies.

- Date: 2027-01-02, 19:28 to 21:20. Machine: the local PC only (RTX 5080 16 GB, also the display card), environment `external/8dna26/.venv-cu128`; one program at a time through `results/coflo150a/gpu.sh`, each under a bound of 30 GB on its memory and 0.8 of the device memory. GPU time in all: about 30 minutes in ten launches, four of them probes.
- Authority: the owner's directive (`evaluation/164/sources/00_directive.txt`, B3), as the controller of the optimisation session passed it on. No training, no new architecture, no new default.
- **What kind of progress this is:** a measurement of the **selective update of the learned Global factors** (which factors an edit keeps): sections 4 and 5. What the tolerance costs in time is **runtime** and stands apart in section 6. Nothing of `coflo/` changes.
- Code: `eba26ba3`. Weights as they are, all on the partition in force (after WL141B): LR3 `results/coflo140d/shelf/generator.pt` (140D, 7,152 patches); Spaceship `results/coflo140e/trained/{pillars,floor}_many_1.pt` (140E, 8,228 patches; the files that `results/coflo162/three/<scene>.generator` name); Dining Room `results/coflo141b/dining_nofit_1/generator.pt` (141B, 4,107 patches, checked at load).
- Evaluation: `evaluation/175/` (`tables.md` holds every table of this record in full and per edit, `summary.json` every number). Scripts: `experiments/coflo175/`. Raw data: `results/coflo175/` (not tracked).

## 1. The question

A Global generator makes four factors per patch: c and Q take the source's light into the scene's latent g, P and a take the latent to the patch's incident Global light, E_p = B (a_p P_p g). After an edit the renderer (`coflo/transport/kept_factors.py`, KeptFactors) makes the tokens, Q and P of all patches anew, and c and a only on the patches whose token has moved by more than 0.1 of its length from the one they were made from, or whose frame has turned by more than 0.1 rad. Worklog 164 left 0.1 as an engineering parameter and asked for what was missing:

1. the tolerance swept, so that cost and error are a relation and not one point;
2. at the number of patches that the rule makes again, an oracle and a random choice;
3. c and a kept with Q and P new (the rule) against all four kept;
4. three errors kept apart: against all four factors made anew at the same geometry and light, against path tracing, and what reuse adds to the error that is there anyway.

## 2. Stated before the numbers (19:50, `results/coflo175/PROGRESS.md`)

Hypothesis: "0.1 by the distance of the tokens suffices". The two conditions are the task's; the margins are mine and were fixed then. It is rejected if one of them holds:

- **R1, the choice.** At the number of patches that the rule makes again at 0.1, an oracle that chooses the patches by the true error of their kept factors leaves clearly less deviation of E from all four factors made anew at the same geometry and light. Deviation D: L2 of E's mode coefficients over all patches in the metric of the modes, relative (the `l2` of worklog 149A). "Clearly": in at least one scene the median over its edits of the gap 1 - D_oracle / D_rule is larger than the noise of two placements of that scene, which is the median over its pairs of mirrored placements (the same thing moved or turned by the same amount to the two sides) of |D_rule(A) - D_rule(B)| / mean; and D_rule - D_oracle is above what two makings of all factors at the same geometry differ by (the rounding of the tensor cores). Edits at which the rule makes no patch or every patch again are left out.
- **R2, the tolerance.** Another tolerance of the sweep (0.025, 0.05, 0.2, 0.4) gives an image that path tracing does not tell apart from the image at 0.1, at a lower frame time. "Not told apart": in every scene and edit with a path-traced reference the arm's relative L2 against the reference (pixels, %) differs from that of 0.1 by no more than what two askings of the image at 0.1 differ by in that number (another seed of the source state and of the camera). "Lower frame time": the median frame in motion at 4 samples is lower than at 0.1 by more than what two measurements of 0.1 in the same launch differ by, in at least one scene, and not higher by more than that in any other.

Added after the first numbers of LR3 were seen, beside the condition and not part of it: an oracle that knows no light (19:57), where the error of kept factors lies (20:00), and the deviation as the L2 of a field over the surfaces (20:21). Each is marked "added" where it appears.

## 3. How it was measured

**Scenes and edits.** The making is always at a rest pose, then one edit inside the trained range:

| scene | rest | edits of the E study | edits with an image and a path-traced reference |
| --- | --- | --- | --- |
| LR3 (lamps, no environment) | every thing at rest | sofa -2, -5, +5, -10, +10, -20, -40 cm; table -5, +5, -20, +20, -50, +50 cm; table turned -15, +15, -30, +30 degrees (17) | sofa -40 cm; table +30 degrees (reference made here: Mitsuba's path tracer on the adapter's camera rays, 2 x 2,048 samples) |
| Spaceship among pillars; the same with the floor of 0.5 | frame 0 of the measured motion (rise 0.15, turn 30 degrees) | ship -5, +5, -20, +20, -50, +50 cm along x; -20, +20 cm along z; up and down 10 cm; turned -5, +5, -15, +15, -45, +45 degrees; frames 16 and 32 of the motion (18) | frames 16 and 32 (`three.references`, 32,768 samples) |
| Dining Room (sky and sun through windows) | frame 0 of the measured motion of its five records | the ceramics -6, +6, -18, +18 cm along z and -12, -60 cm along x; the artwork -16, +16 cm; each of the two lamps -16, +16 cm; frames 16 and 32 of the motion, all five at once (14) | frames 16 and 32 (`C:/Projects/NRC_DiningRoom`, 8,192 samples) |

The Dining Room's records move the ceramics, the artwork and two lamps; no chair. BMW27 was not run: with its generator it does not fit the card (16 GB). Worklog 167's addendum has its factors over placements on LabServer69.

**E study (no image, no tracing noise).** The renderer gives, at the rest pose and at every edit, the generator's inputs (PatchGeometry) and the source state's moments as a build asks them (30 builds at rest and at the edits with an image, 4 at the others). Then the renderer is dropped, and for every edit the four factors of all patches are made at both poses with the generator's own heads (`lib175.Bank`, 32-bit products). E = a P (sum of Q c m) is put together from any mix of the two sets under the ONE source state of the edit's pose. Measures against E with all four factors new (those of worklog 149A): `L2` over all patches in the metric of the modes (the measure of the condition), the flux per patch, and the single patches with at least a thousandth of the mean flux. Arms:

- **rule**: c and a of the rest pose where the change (the larger of the token's relative distance and the frame's turn) is within the tolerance, Q and P new everywhere; **all four**: Q and P kept there as well;
- **oracle**: as many patches made again as the rule makes, those whose kept c and a, each alone, leave the largest squared error of E over all patches (exact for one patch; through c next to nothing goes, see 4.2); **random**: as many at random, mean of 5 draws;
- **oracle that knows no light** (added): as many, by how far the patch's operator a P is off with the kept a, absolute and relative; no moments enter;
- **by factor**: one kind of factor of the rest pose on all patches, the others new.

**Images.** `FirstHitRenderer` as it is by default, no Reconstructor. Its KeptFactors is replaced by a subclass that can be told which patches hold (`lib175.ArmFactors`; without a plan it is KeptFactors, section 9). For every arm the factors are taken back to the making at rest and the state is composed from ONE source state of the edit's pose, so two arms differ by the learned factors alone. Images without camera noise, the same numbers of the camera in every arm: LR3 16 x 16 samples; the Spaceship and the Dining Room 16 sub-pixels x 16 samples under the scene's pixel filter, as their references have it. Seeds: the renderer's default; camera 1000 (+7 j in LR3, + j else); "another asking": the source state asked with seed + 1 and the camera from 5000; random patches 175 to 179; path tracing 77001 and 78001.

**Noise floors.** Two makings of all factors (tensor cores against 32 bit): 0.015 % (LR3), 0.039 % (pillars), 0.034 % (floor), 0.045 % (Dining Room) of E's L2. A composition repeated from the same source state: the image agrees to 136 dB and better. Two askings: 0.002 to 0.17 points of the L2 against path tracing (given with each scene). Two placements: the mirrored pairs. The two halves of LR3's path-traced reference differ by 5.2 % per pixel and 0.67 % in blocks of 8 x 8.

**Times** (section 6): the renderer with its own KeptFactors, only `tolerance` set; in motion, each frame another pose; medians over a round (LR3 96 frames: sofa and table at once; the others 48 frames: the measured motion); 0.1 measured twice.

**Checks.** KeptFactors' own E against this folder's arithmetic for the same choice of patches: 1.1e-4 to 5.1e-4 on flat patches and on those with directions, in every arm with a given choice and in every scene (the tensor cores' rounding). The two ways of this folder to put E together agree to the last bit.

## 4. Selective update of the learned factors: E against all four made anew

### 4.1 The tolerance swept (medians over the edits of a scene; L2 of E, %)

| scene | tolerance | made again, % of the patches (least to most) | of what moves / of what stands, % | rule | oracle at the same number | oracle that knows no light (absolute; added) | random | rule with Q and P kept too |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR3 | 0.025 | 2.5 (1.5 to 20.3) | 100 / 1.3 | 0.104 | 0.044 | 0.045 | 0.794 | 0.183 |
| | 0.05 | 1.9 (1.0 to 16.6) | 96 / 0.7 | 0.172 | 0.052 | 0.053 | 0.809 | 0.276 |
| | **0.1** | 1.4 (0.2 to 9.3) | 30 / 0.3 | **0.325** | **0.163** | 0.165 | 0.850 | 0.463 |
| | 0.2 | 0.4 (0.0 to 3.7) | 5 / 0.2 | 0.574 | 0.388 | 0.399 | 0.857 | 0.843 |
| | 0.4 | 0.1 (0.0 to 1.6) | 0 / 0.0 | 0.726 | 0.621 | 0.622 | 0.859 | 1.391 |
| Dining Room | 0.025 | 2.2 (1.1 to 11.5) | 100 / 0.5 | 0.123 | 0.087 | 0.087 | 1.691 | 0.382 |
| | 0.05 | 1.5 (0.8 to 9.4) | 100 / 0.2 | 0.224 | 0.111 | 0.111 | 1.691 | 0.599 |
| | **0.1** | 1.0 (0.4 to 8.4) | 82 / 0.1 | **0.773** | **0.253** | 0.254 | 1.691 | 1.718 |
| | 0.2 | 0.5 (0.0 to 5.1) | 24 / 0.0 | 1.464 | 0.488 | 0.488 | 1.692 | 2.503 |
| | 0.4 | 0.0 (0.0 to 0.9) | 0 / 0.0 | 1.593 | 1.493 | 1.494 | 1.692 | 2.690 |
| pillars | 0.025 | 44.7 (39.5 to 49.7) | 100 / 1.1 | 0.919 | 0.004 | 0.004 | 1.150 | 2.705 |
| | 0.05 | 39.1 (14.7 to 44.4) | 88 / 0.0 | 1.735 | 0.006 | 0.007 | 1.246 | 4.618 |
| | **0.1** | 5.8 (0.3 to 44.3) | 13 / 0.0 | **2.165** | **0.024** | 0.025 | 1.357 | 5.402 |
| | 0.2 | 0.0 (0.0 to 44.3) | 0 / 0.0 | 2.166 | 0.978 | 0.978 | 1.359 | 5.402 |
| | 0.4 | 0.0 (0.0 to 44.3) | 0 / 0.0 | 2.177 | 1.705 | 1.705 | 2.081 | 5.419 |
| floor of 0.5 | 0.025 | 41.9 (15.1 to 44.5) | 94 / 0.0 | 0.411 | 0.010 | 0.011 | 0.285 | 1.281 |
| | 0.05 | 18.7 (0.7 to 44.3) | 42 / 0.0 | 0.456 | 0.022 | 0.023 | 0.326 | 1.284 |
| | **0.1** | 1.7 (0.0 to 44.3) | 4 / 0.0 | **0.463** | **0.054** | 0.056 | 0.343 | 1.286 |
| | 0.2 | 0.1 (0.0 to 44.3) | 0 / 0.0 | 0.463 | 0.100 | 0.100 | 0.345 | 1.286 |
| | 0.4 | 0.0 (0.0 to 44.3) | 0 / 0.0 | 0.463 | 0.282 | 0.282 | 0.427 | 1.305 |

- In the two rooms the deviation falls with the tolerance as one would expect: LR3 0.73 % at 0.4, 0.33 at 0.1, 0.10 at 0.025; the Dining Room 1.59, 0.77, 0.12; with 0.1 to 2.5 % of the patches made again (up to 20 % when the sofa goes 40 cm).
- In the two Spaceship scenes it does not, in this measure (section 7 has another): between 0.4 and 0.05 the rule makes up to 39 % of the patches again and the deviation stays where it is (pillars 2.18 to 1.74 %, floor 0.46 %). What the rule makes again there is the ship; what E is off by lies elsewhere (4.2).
- A random choice of as many patches leaves less than the rule in the two Spaceship scenes at 0.1 (medians 1.36 against 2.17 %, 0.34 against 0.46 %; in 16 and 13 of the 18 edits), and 2.6 and 2.2 times more in the two rooms (more in every edit).
- Per edit, with the flux and the single patches: `evaluation/175/tables.md`.

### 4.2 The oracle at the number of 0.1 (the first condition)

| | LR3 | Dining Room | pillars | floor of 0.5 |
| --- | --- | --- | --- | --- |
| edits counted | 17 | 14 | 18 | 18 |
| rule at 0.1, L2 of E %, least to most over the edits | 0.16 to 0.75 | 0.08 to 2.05 | 0.92 to 3.96 | 0.18 to 1.12 |
| oracle at the same number | 0.03 to 0.38 | 0.05 to 0.48 | 0.002 to 0.067 | 0.002 to 0.087 |
| **gap 1 - oracle / rule, median (largest), %** | **62 (84)** | **60 (89)** | **99 (100)** | **90 (100)** |
| **noise of two placements (mirrored pairs), median, %** | **8** | **30** | **52** | **41** |
| rule - oracle, points of L2 %, median; two makings | 0.193; 0.015 | 0.468; 0.045 | 2.153; 0.039 | 0.394; 0.034 |
| patches the oracle needs for the rule's L2, share of the rule's number, median | 0.24 | 0.36 | one patch | one patch |
| gap of the oracle that knows no light, by the absolute change of a P, median, % (added) | 62 | 60 | 99 | 89 |
| .. by the relative change of a P, against the rule (added) | worse in 13 of 17 edits | worse in 6, better in 8 of 14 | within 1 % in 12 of 18, better in 6 | within 1 % in 16 of 18 |
| share of the oracle's measure that goes through c | 0.000 | 0.000 | 0.000 | 0.000 |

Where the error of kept factors lies (added; medians over the edits; the true error of a patch is the squared deviation of E that its kept c and a leave alone):

| | LR3 | Dining Room | pillars | floor of 0.5 |
| --- | --- | --- | --- | --- |
| share of the true error on the patches of the moved thing | 0.30 | 0.50 | 0.02 | 0.07 |
| .. on patches that the rule holds at 0.1 | 0.20 | 0.09 | 1.00 | 0.99 |
| .. in the 10 patches with most | 0.65 | 0.82 | 0.99 | 0.95 |
| share of the oracle's patches that the rule holds | 0.47 | 0.40 | 0.58 | 0.88 |
| rank agreement of the token's change with the true error | 0.74 | 0.85 | 0.44 | 0.30 |

- The first condition is met in all four scenes: the gap is 62, 60, 99 and 90 % where two placements differ by 8, 30, 52 and 41 %, and the difference is 10 to 55 times what two makings differ by.
- **What the gap is made of.** E's coefficients are fluxes, and a few patches carry much of what kept factors leave: 65 to 99 % of the true error is in ten patches. Floor of 0.5: in every one of the 18 edits the patch that leaves most is one of four neighbouring patches of the ground (`Backdrop_0001`; each 0.13 % of all area, and a tenth of E squared: median 11 %). Its token moves by 0.005 to 0.029 (median 0.013), its own E is off by 0.4 to 2.9 % with a kept (median 1.2), and that alone is 38 to 90 % of the true error (median 57); the rule holds it in every edit at 0.05 and above. The rule compares each patch with itself and does not know how much a patch carries. In the Dining Room the patch that leaves most (of the marble in 6 of 14 edits, else of a lamp's glass, the ceramics or a wall) has a token that has moved by 0.29 (median) and a share of 25 % of the true error, and the rule makes it again in 10 of 14 edits: there the token's change follows the true error more closely (rank agreement 0.85).
- **The oracle does not win by knowing the light.** An oracle that never sees the moments, ordering by the absolute change of the patch's operator a P, is as good as the oracle (gap 62, 60, 99, 89 %). Ordered by the relative change of the same operator it is about where the rule is. So the gap is between a relative and an absolute measure of what a kept a does, not between light known and unknown. Knowing the true change of a P means making a.
- **As a field over the surfaces** (added; each patch's square divided by its area): the gap is 57 % (LR3), 62 % (Dining Room), 82 % (pillars) and 41 % (floor) where two placements differ by 10, 26, 19 and 10 %. The table is in section 7.
- Worklog 149A found the distance "at most 7 % (median of a room) and 12 % (one edit) behind the oracle" in four rooms of 600 to 1,300 patches. On these scenes of 4,107 to 8,228 patches that does not hold.

### 4.3 c and a kept with Q and P new, against all four kept

One kind of factor of the rest pose kept on ALL patches, the others new; L2 of E, %, median over the edits (largest):

| | c | Q | P | a | c and a | Q and P | all four |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR3 | 0.011 (0.17) | 0.012 (0.23) | 1.56 (7.97) | 0.86 (3.29) | 0.86 (3.30) | 1.56 (7.95) | 1.97 (9.70) |
| Dining Room | 0.017 (0.09) | 0.034 (0.28) | 1.73 (16.17) | 1.69 (5.36) | 1.69 (5.36) | 1.73 (16.18) | 2.69 (18.05) |
| pillars | 0.004 (0.02) | 0.058 (0.16) | 3.49 (8.48) | 2.18 (4.05) | 2.18 (4.05) | 3.49 (8.55) | 5.42 (12.14) |
| floor of 0.5 | 0.014 (0.04) | 0.018 (0.11) | 0.92 (2.89) | 0.47 (1.12) | 0.46 (1.12) | 0.94 (2.90) | 1.31 (3.78) |

- P is the factor whose holding costs most, a the second; c and Q hold (at most 0.28 % in any edit). That is what worklog 149A found on small rooms.
- At 0.1, keeping Q and P as well where c and a are kept raises the deviation from 0.33 to 0.46 % (LR3), 0.77 to 1.72 % (Dining Room), 2.17 to 5.40 % (pillars) and 0.46 to 1.29 % (floor): making Q and P anew on every patch, as the rule does, takes away 30 to 64 % of what all four kept would leave.
- "Nothing made again" (c and a of the rest pose on all patches, Q and P new) is the column "c and a": in the Spaceship scenes the rule at 0.1 is there already (2.17 against 2.18 %, 0.463 against 0.463 %); in the rooms it takes away more than half (0.33 against 0.86 %, 0.77 against 1.69 %).

## 5. Selective update of the learned factors: the image, three errors apart

One source state for all arms, no camera noise, no Reconstructor. "Adds": the arm's L2 against path tracing less that of all anew, in points of per cent. Every arm of every edit: `evaluation/175/tables.md`.

| scene, edit | arm | patches made again | image off all anew: L2 % (dB) | against path tracing: L2 % | what reuse adds, points |
| --- | --- | --- | --- | --- | --- |
| LR3, sofa -40 cm | all four made anew | 7,152 | 0 | 5.283 (blocks 3.162) | 0 |
| | rule 0.025 | 1,453 | 0.136 (67.4) | 5.287 | +0.004 |
| | rule 0.05 | 1,189 | 0.161 (65.9) | 5.288 | +0.005 |
| | **rule 0.1** | 667 | **0.203 (62.7)** | **5.291** (blocks 3.170) | **+0.009** |
| | rule 0.2 | 266 | 0.239 (59.7) | 5.315 | +0.032 |
| | rule 0.4 | 111 | 0.280 (57.9) | 5.323 | +0.040 |
| | oracle at the number of 0.1 | 667 | 0.162 (65.5) | 5.288 | +0.005 |
| | random at the number of 0.1 | 667 | 0.399 (54.9) | 5.318 | +0.036 |
| | rule 0.1 with Q and P kept too | 667 | 0.383 (56.1) | 5.309 | +0.026 |
| | nothing made again | 0 | 0.424 (54.3) | 5.324 | +0.041 |
| | no update at all | 0 | 1.419 (43.8) | 5.498 (blocks 3.493) | +0.215 |
| | two askings of 0.1 differ by | | 1.42 (the camera's numbers) | 0.003 | |
| LR3, table +30 degrees | rule 0.025 to 0.4 | 112 to 90 | 0.019 (83) | 5.497 (all anew 5.498) | -0.001 |
| | no update at all | 0 | 0.034 (74.6) | 5.497 | -0.001 |
| | two askings of 0.1 differ by | | | 0.003 | |
| Dining Room, frame 16 / 32 | rule 0.025 | 470 / 439 | 0.002 / 0.003 (97 / 100) | 5.875 / 5.820 (as all anew) | -0.000 / -0.000 |
| | **rule 0.1** | 347 / 296 | **0.005 / 0.005 (95 / 97)** | 5.875 / 5.821 | -0.000 / +0.000 |
| | rule 0.2 | 210 / 99 | 0.007 / 0.009 (93 / 95) | 5.875 / 5.821 | -0.000 / +0.001 |
| | rule 0.4 | 37 / 21 | 0.017 / 0.012 (88 / 92) | 5.878 / 5.822 | +0.002 / +0.002 |
| | oracle at the number of 0.1 | 347 / 296 | 0.002 / 0.003 (97 / 100) | 5.875 / 5.820 | +0.000 / -0.000 |
| | nothing made again | 0 | 0.023 / 0.012 (87 / 91) | 5.879 / 5.821 | +0.004 / +0.001 |
| | no update at all | 0 | 0.115 / 0.054 (74 / 80) | 5.899 / 5.831 | +0.024 / +0.010 |
| | two askings of 0.1 differ by | | | 0.171 / 0.034 | |
| pillars, frame 16 / 32 | rule 0.05, 0.1, 0.2 | 3,646 to 3,649 (the ship) | 0.0007 / 0.0017 (116 / 109) | 2.113 / 2.096 (as all anew) | 0.000 / 0.000 |
| | rule 0.4 = nothing made again | 0 | 0.0069 / 0.0071 (88) | 2.114 / 2.096 | +0.000 / -0.001 |
| | no update at all | 0 | 0.0096 / 0.0096 (86) | 2.114 / 2.096 | |
| | two askings of 0.1 differ by | | | 0.002 / 0.036 | |
| floor of 0.5, frame 16 / 32 | rule 0.025 to 0.2 | 3,646 to 3,657 | 0.0038 / 0.0016 (99 / 106) | 2.470 / 2.503 (all anew 2.470 / 2.502) | -0.000 / +0.000 |
| | rule 0.4 | 38 / 18 | 0.012 / 0.010 (84 / 85) | 2.474 / 2.501 | +0.005 / -0.001 |
| | oracle at the number of 0.1 | 3,646 | 0.0015 / 0.0003 (101 / 113) | 2.470 / 2.502 | 0.000 |
| | no update at all | 0 | 0.018 / 0.014 (80 / 82) | 2.473 / 2.502 | +0.003 / +0.000 |
| | two askings of 0.1 differ by | | | 0.004 / 0.013 | |

The three errors, at the rule of 0.1:

1. **Against all four factors made anew** (no tracing noise): E 0.16 to 0.75 % (LR3), 0.08 to 2.05 % (Dining Room), 0.9 to 4.0 % (pillars), 0.2 to 1.1 % (floor) in L2; the image 0.20 % (62.7 dB) in LR3 after the sofa's 40 cm and 0.02 % after the table's turn, 0.005 % in the Dining Room, 0.0007 to 0.004 % (99 to 116 dB) in the Spaceship scenes.
2. **Against path tracing**: 5.29 % per pixel in LR3 (3.17 % in blocks; the reference's own two halves differ by 5.2 % per pixel and 0.67 % in blocks), 5.9 and 5.8 % in the Dining Room (blocks 2.9 and 2.7 %), 2.1 and 2.5 % in the Spaceship scenes. These are the errors of the whole renderer and of the references' noise, with or without reuse.
3. **What reuse adds to it**: +0.009 points in LR3 after the sofa's 40 cm (5.283 to 5.291 %; two askings differ by 0.003); nothing that two askings tell apart after the table's turn, in the Dining Room and in the Spaceship scenes. Making nothing again adds 0.041 points in LR3, no update at all 0.215.

- The oracle's advantage in E (4.2) is 0.004 points of the image's error in LR3 (5.291 against 5.288 %) and nothing elsewhere. In the Spaceship scenes the learned Global light is so small a part of the picture that even no update at all moves the image by 0.01 to 0.02 %; in the Dining Room by 0.05 to 0.11 %.
- For scale, the generators' own error of E against traced light (other records, not measured here): LR3 2.1 % over all patches and 4.7 % on moved things (140D, 160), the ship's read patches 13 and 23 % (140E), the Dining Room 2.8 % per patch on held placements (141B).
- Figures: `evaluation/175/02_` to `09_`: the arms and their differences on one absolute scale. No arm has other patches than another; the partition is the scene's, so none is drawn.

## 6. Runtime: what the tolerance costs in motion

The renderer as it is, its own KeptFactors, no Reconstructor; every frame another pose. This is not the selective update itself: it is what making fewer or more factors again does to a frame.

| scene | tolerance | frame at 4 samples, ms | at 1 sample, ms | build alone, ms | generator step, ms | c and a made again a frame, % of the patches | peak memory, GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR3 | 0.025 | 35.68 | 34.30 | 28.04 | 3.10 | 15.0 | 8.3 |
| | 0.05 | 34.92 | 33.66 | 27.32 | 2.63 | 10.6 | 8.3 |
| | **0.1** | **33.77, 34.32** | 32.03, 32.12 | 26.04, 26.33 | 2.38 | 3.0 | 8.3 |
| | 0.2 | 32.91 | 31.33 | 25.54 | 2.33 | 0.6 | 8.3 |
| | 0.4 | 32.72 | 31.19 | 25.36 | 2.29 | 0.1 | 8.3 |
| | none ever again | 32.59 | 31.26 | 25.78 | 2.28 | 0 | 8.3 |
| | 0: every changed patch again | 46.81 | 45.34 | 39.36 | 14.21 | 100 | 8.3 |
| Dining Room | 0.025 | 14.17 | 13.90 | 12.77 | 1.12 | 8.5 | 4.1 |
| | 0.05 | 14.18 | 13.70 | 12.96 | 1.36 | 7.7 | 4.1 |
| | **0.1** | **14.21, 14.12** | 13.23, 13.22 | 12.92, 13.13 | 1.38 | 5.4 | 4.1 |
| | 0.2 | 14.11 | 13.12 | 12.82 | 1.18 | 1.5 | 4.1 |
| | 0.4 | 13.72 | 13.25 | 12.55 | 1.08 | 0.1 | 4.1 |
| | none ever again | 13.62 | 13.43 | 12.73 | 1.20 | 0 | 4.1 |
| | 0: every changed patch again | 21.06 | 20.92 | 19.89 | 8.01 | 100 | 4.1 |
| pillars | 0.025 | 27.00 | 25.28 | 24.62 | 5.16 | 35.6 | 6.2 |
| | 0.05 | 23.92 | 22.31 | 21.41 | 2.00 | 17.9 | 6.2 |
| | **0.1** | **23.39, 23.04** | 21.39, 21.25 | 20.49, 20.54 | 1.04 | 8.3 | 6.2 |
| | 0.2 | 22.20 | 20.66 | 19.86 | 0.24 | 3.7 | 6.2 |
| | 0.4 | 21.70 | 20.08 | 19.44 | 0.23 | 1.8 | 6.2 |
| | none ever again | 21.72 | 20.05 | 19.32 | 0.23 | 0 | 6.2 |
| | 0: every changed patch again | 36.03 | 34.39 | 33.60 | 14.03 | 100 | 6.2 |
| floor of 0.5 | 0.025 | 26.74 | 25.01 | 24.37 | 4.79 | 31.6 | 6.2 |
| | 0.05 | 23.67 | 21.86 | 21.05 | 1.49 | 16.1 | 6.2 |
| | **0.1** | **23.76, 22.95** | 20.96, 21.15 | 20.63, 20.56 | 0.92 | 8.1 | 6.2 |
| | 0.2 | 22.63 | 20.94 | 20.04 | 0.24 | 4.0 | 6.2 |
| | 0.4 | 22.71 | 20.81 | 20.01 | 0.27 | 1.9 | 6.2 |
| | none ever again | 21.94 | 20.05 | 19.44 | 0.24 | 0 | 6.2 |
| | 0: every changed patch again | 36.23 | 34.60 | 33.86 | 14.15 | 100 | 6.2 |

- Two measurements of 0.1 in one launch differ by 0.55 ms (LR3), 0.08 (Dining Room), 0.35 (pillars) and 0.81 ms (floor) at 4 samples.
- The factor step alone at one pose, the device idle before and after (ms; pillars / floor / Dining Room): tokens 1.59 / 1.61 / 0.76; Q and P of all patches 0.26 / 0.25 / 0.15; c and a of 1 % of the patches 0.24 / 0.24 / 0.24, of 10 % 1.30 / 1.34 / 0.67, of all 12.3 / 12.5 / 6.4; putting E together 0.84 / 0.82 / 0.60. LR3: section 7.
- Keeping factors at all is worth 13.0 (LR3), 6.9 (Dining Room), 12.6 and 12.5 ms (Spaceship) of a frame: 0.1 against every changed patch made again.
- Between 0.1 and "none ever again" lie 1.2 ms (LR3), 0.6 (Dining Room), 1.7 and 1.8 ms (Spaceship). 0.2 takes 0.9, 0.1, 1.2 and 1.1 ms of them; 0.4 takes 1.1, 0.5, 1.7 and 1.1 ms. 0.025 costs 1.9, 3.6 and 3.0 ms more than 0.1 in LR3 and the Spaceship scenes and nothing in the Dining Room.
- Peak device memory does not depend on the tolerance.

## 7. Added at the end of the batch

Launch E (21:01 to 21:07) made the E study of LR3 and of the pillars once more with what was added at 20:21, timed LR3's factor step alone and ran the test of section 9. The numbers of 4.1 to 4.3 came out the same (LR3's rule at 0.1: to 4e-9 of E): the launches repeat.

**E as a field over the surfaces** (added; each patch's square divided by its area, so a patch counts by its radiance and not by its flux; L2, %, medians over the edits):

| scene | tolerance | rule | oracle of this measure at the same number | random at the same number |
| --- | --- | --- | --- | --- |
| LR3 | 0.025 / 0.05 / **0.1** / 0.2 / 0.4 | 0.107 / 0.186 / **0.406** / 0.775 / 0.894 | 0.058 / 0.068 / **0.202** / 0.486 / 0.751 | 0.894 / 0.912 / 0.959 / 0.967 / 0.969 |
| Dining Room | 0.025 / 0.05 / **0.1** / 0.2 / 0.4 | 0.183 / 0.290 / **1.230** / 2.309 / 2.309 | 0.111 / 0.144 / **0.324** / 0.804 / 2.286 | 2.307 / 2.307 / 2.307 / 2.309 / 2.309 |
| pillars | 0.025 / 0.05 / **0.1** / 0.2 / 0.4 | 0.561 / 1.233 / **2.154** / 2.331 / 2.734 | 0.055 / 0.095 / **0.533** / 2.192 / 2.734 | 2.221 / 2.442 / 2.846 / 3.142 / 3.142 |
| floor of 0.5 | 0.025 / 0.05 / **0.1** / 0.2 / 0.4 | 0.614 / 1.133 / **1.565** / 1.566 / 2.064 | 0.078 / 0.346 / **1.143** / 1.563 / 2.064 | 1.858 / 2.105 / 2.153 / 2.161 / 2.507 |

Gap 1 - oracle / rule at 0.1, median over the edits, and the noise of two placements in the same measure: LR3 57 and 10 %, Dining Room 62 and 26 %, pillars 82 and 19 %, floor of 0.5 41 and 10 %.

- In this measure the rule's deviation falls with the tolerance in the Spaceship scenes too (pillars 2.7 % at 0.4, 2.2 at 0.1, 0.6 at 0.025), and a random choice is worse than the rule in every scene. That the rule gained nothing there and lost to a random choice (4.1) belongs to the measure of the condition, which counts a patch by the square of its flux: ten patches carry 96 % of E squared among pillars and 50 % on the floor of 0.5 (LR3 1 %, Dining Room 8 %).
- The gap to the oracle stays above the noise of two placements in all four scenes.

**The patch whose kept factors leave most** (added; medians over the edits of a scene):

| | LR3 | Dining Room | pillars | floor of 0.5 |
| --- | --- | --- | --- | --- |
| its surface | `Rug` in 10 of 17 edits; else `Floor`, `Sofa_0002`, `Sofa_0003`, `WhitePaint_0006` | `WhiteMarble` in 6 of 14; else a wall, the ceramics, the lamps | `Backdrop_0001` in 18 of 18 (4 patches) | `Backdrop_0001` in 18 of 18 (4 patches) |
| its share of all area, % | 0.02 | 0.04 | 0.13 | 0.13 |
| its share of E squared (as flux), % | 0.0 | 0.6 | 25 | 11 |
| its share of the true error, % | 16 | 25 | 61 | 57 |
| change of its token | 0.19 | 0.29 | 0.035 | 0.013 |
| its own E off with a kept, % | 21 | 13 | 3.4 | 1.2 |
| held by the rule at 0.1, edits | 5 of 17 | 4 of 14 | 18 of 18 | 18 of 18 |

- Two pictures. In the rooms the worst patch is a small one whose light changes much (a patch of the rug, 21 % off) and whose token has moved by more than 0.1 in most edits: the rule makes it again. In the Spaceship scenes it is a bright patch of the ground that is 1 to 3 % off with a token moved by 0.01 to 0.04: the rule holds it in every edit.

**LR3's factor step alone** (ms): tokens 1.29; Q and P of all patches 0.23; c and a of 1 % of the patches 0.30, of 10 % 1.22, of all 10.9; putting E together 2.50.

## 8. Verdict against the stated condition

- **R1 is met** in all four scenes: at the number of patches that the rule makes again at 0.1, the oracle leaves 62, 60, 99 and 90 % less deviation of E (medians) where two placements differ by 8, 30, 52 and 41 %, and the difference is far above what two makings differ by. **By the condition as it was written, "0.1 by the distance of the tokens suffices" is rejected**: the distance of the tokens does not choose the patches whose kept factors cost E most.
- **R2 is not met.** 0.2 and 0.4 are faster than 0.1 by more than the noise (0.1 to 1.7 ms), but in LR3 after the sofa's 40 cm their image is further from path tracing than that of 0.1 by 0.023 and 0.032 points, where two askings differ by 0.003; and 0.4 on the floor of 0.5 by 0.005 where two askings differ by 0.004 (frame 16). In the other six edits with a reference no tolerance is told apart from 0.1. 0.025 and 0.05 are slower, and after the sofa's 40 cm nearer to path tracing by 0.004 and 0.003 points.

What the verdict does not say:

- It is a verdict about E. In the image the rule at 0.1 adds 0.009 points to an error of 5.28 % against path tracing in LR3 and nothing measurable in the other three scenes; the oracle would take back 0.004 of the 0.009.
- R1 is decided in the measure that was fixed beforehand (E's coefficients as fluxes), which a few patches dominate. As a field over the surfaces (section 7) the gap is 57, 62, 82 and 41 % against noises of 10, 26, 19 and 10 %: smaller in the Spaceship scenes, above the noise in all four.
- The oracle's order needs the true change of a patch's a P, which costs what making a costs. Nothing here shows a measure that is both cheap and as good.
- The differences that R2 rests on are a hundred times smaller than what the two halves of LR3's reference differ by per pixel. They are differences between arms that share the reference and every random number, and they have one sign (every kept arm is further from path tracing than all anew); whether 0.02 to 0.03 points are worth 0.9 to 1.1 ms of LR3's frame is the owner's rule to apply, not this record's.

## 9. Tests and checks

- **ArmFactors without a plan is KeptFactors to the bit** (`experiments/coflo175/test_arm_factors.py` on LR3, `results/coflo175/test_lr3.json`: passed). Both are given the same making at rest and then the sofa's 40 cm: the same 667 patches are made again, every kept array (token, frame, c, Q, P, a summed, a by bin) is equal to the bit, and so are E's numbers as they go into the state. A plan that holds exactly the 6,485 patches that the rule held gives the same arrays and the same E to the bit. (The file's count of patches made again under that plan reads 0: it is read after a second, empty follow; the arrays are the proof.) A first version of the test failed at 20:03 by its own fault, the trap below.
- **Probe** before the launches (`results/coflo175/probe_lr3.log`): at rest KeptFactors' E against this folder's own arithmetic 1.1e-4 (flat patches) and 1.6e-4 (with directions), as predicted (3e-4 of the tensor cores); the image of a composition repeated: 5e-6 % apart.
- In every image launch every arm with a given choice of patches is checked against this folder's arithmetic: at most 5.1e-4 (`pictures_<scene>.json`, `against_this`).
- `tests/` was not run: nothing of `coflo/` or `tests/` is changed, and no new behaviour is added to the renderer.
- **A trap for other scripts.** A PatchGeometry handed out by `LinkCoupling.patch_geometry` is not valid after the next pose. In the probe, tokens made later from the rest pose's geometry gave 58 patches over 0.1 where the renderer found 119, and the E of kept factors was 0.4 to 0.9 % off; with a copy taken at once (`lib175.kept_geometry`) both agree. Which of its fields is written over was not looked for. KeptFactors is not concerned: it keeps tokens, not geometries.

## 10. Own assessment (not a verdict)

- The rule is relative: every patch is compared with its own token. What E is off by is absolute: a patch that carries a tenth of the light and is 1 % off counts for more than a hundred dim ones that are 10 % off. The findings of section 4 follow from that. How much other tolerances mend depends on the measure: counted as flux, nothing down to 0.05 in the Spaceship scenes; counted as a field, a factor of 2.5 to 4 between 0.1 and 0.025 (section 7).
- In the image nothing of it shows at the size that was measured here, on two edits a scene and these weights.
- Open: whether a measure that knows a patch's share of the operator without making a exists (the tokens are there before the factors; the size of a P of the making is there as well); how the gap behaves over a sequence of edits, where kept factors come from many makings; whether an image with the Reconstructor or at 4 samples tells the arms apart differently; BMW27.

## 11. Limits

- One making and one edit per case. In motion the kept factors come from makings at many poses, each within the tolerance; the images here do not cover that, the times do.
- Images: two edits a scene. In the Spaceship scenes both turn the ship by 22.5 degrees, so the rule makes the same patches again at 0.05, 0.1 and 0.2: those images do not tell these tolerances apart, whatever E does. Smaller moves of the ship have no path-traced reference.
- The oracle is exact for one patch kept alone and is applied to many; what goes through c and would add up over patches is below a thousandth of its measure.
- The rule of the E study is applied to tokens of 32-bit products, the renderer's to tokens of the tensor cores: at the threshold a few patches differ (LR3's sofa by 5 cm: 121 against 119).
- LR3's reference was made here with 2 x 2,048 samples; its noise is most of the 5.3 % per pixel. Two askings differ by 0.17 points in the Dining Room's frame 16 (another asking of the sky and sun), so R2's test is weak there.
- The image arm "oracle that knows no light" orders by the relative change of a P; the absolute one was measured in E only.
- No Reconstructor in any image or time. The sealed motions of worklog 163 were not run and nothing was tuned on them.
- Frame times are medians of one run each, 0.1 twice.
- BMW27 not run.

## 12. Files

- `experiments/coflo175/`: `lib175.py` (the scenes, Bank, Light, the oracles, ArmFactors, the images), `reuse.py` (E study), `pictures.py` (images), `times.py` (runtime), `probe.py`, `test_arm_factors.py`, `report175.py`, `run.sh`, `all.sh` and `steps.sh` (several steps under one hold of the GPU lock).
- `evaluation/175/`: `index.html`, `index.pdf`, `tables.md`, `summary.json`, `manifest.json`, figures `01_` to `09_`.
- `results/coflo175/` (not tracked): `reuse_<scene>.json`, `reuse_<scene>_masks.pt`, `pictures_<scene>.json/.npz`, `times_<scene>.json`, `test_<scene>.json`, the logs `all_<scene>.log`, `all_again.log`, `probe_lr3.log`, `PROGRESS.md`.
- Nothing under `coflo/`, `tests/` or `docs/` but this record was changed.
