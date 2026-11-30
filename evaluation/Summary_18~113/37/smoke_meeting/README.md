# Worklog 37 — Lab-Meeting Smoke Test: Selective vs Frozen vs Full Recompute (2026-10-19)

This is a preliminary smoke test, kept separate from the formal Architecture Batch 4 arms (400 T1 images), which are still running.

- **Protocols:**
  - `experiments/rna_selective_reconstruction_lego/protocol/b4_smoke_meeting_v1.json`
  - amendment 1 (adds the full-recompute arm, declared before it was trained)
- **Numbers:** `smoke_metrics.json`. **Hashes and sources:** `manifest.json`.

## Arms

All three arms run on the same scene and edit:
- Lego (A) plus a red box (B);
- T0 → T1 moves B by +0.44 m.

| arm | learned state on T1 |
|---|---|
| C frozen | SO_T0, the T0 model: 17 Surface-Owned units trained on the full 400-image T0 set. Not updated. |
| **B selective** | SO_T0 with the 8 oracle-dirty units D\* = {0, 2, 3, 6, 7, 8, 13, B} cold re-initialised and re-trained. The other 9 units are frozen and bit-identical. |
| A full recompute | All 17 units trained from scratch. |

The B and A arms share the same budget:
- the same **128-image T1 subset** (RR_SEED 4705);
- 250 epochs, seed 0;
- the unchanged trainer, loss, optimiser and schedule;
- the same CPU cores and the same concurrent CPU render.

Evaluation: 16 held-out T1 views, never used in training. References are 4096-spp path traced; the composition is PU. Regions were fixed in advance from the paired T0/T1 references.

## Quality (display MSE / PSNR; 90% bootstrap CI over views of the paired difference)

| region | pixels | C frozen | **B selective** | A full | B − C | B − A |
|---|---|---|---|---|---|---|
| **physically changed A surfaces** | 287 k | 23.06 dB | **31.61 dB** | 31.79 dB | −86% MSE, CI [−0.0050, −0.0030], 16/16 views | CI [−0.00004, +0.00012]: **not distinguishable** |
| D\*-owned (re-learned units) | 1.47 M | 27.75 dB | **31.36 dB** | 31.18 dB | CI [−0.0014, −0.0005] | CI [−0.00006, −0.00001] |
| moved box B | 156 k | 25.27 dB | **37.05 dB** | 36.20 dB | CI [−0.0051, −0.0009] | CI [−0.00008, −0.00001] |
| V\*-owned (reused units) | 2.39 M | 32.63 dB | **32.62 dB** | 29.66 dB | +0.16% (PU band only) | CI [−0.0010, −0.0003]: B better |
| physically unchanged A surfaces | 3.20 M | 32.78 dB | **31.96 dB** | 29.80 dB | **+21% MSE**, CI [+0.00006, +0.00017] | CI [−0.0007, −0.0002]: B better |
| whole image (pooled) | 3.86 M | 30.10 dB | **32.10 dB** | 30.18 dB | CI [−0.0006, −0.0002] | CI [−0.0006, −0.0002]: B better |

HDR logL1 (whole image, PU): frozen 0.0112, selective 0.0106, full 0.0129.

### Reading the table

- **Selective re-learning removes the stale GI.** On the physically changed surfaces, the selective update matches full recomputation within noise: 31.6 vs 31.8 dB, against 23.1 dB frozen.
- **Selective beats full recompute on the whole image.** This is because the 9 reused units keep the quality they learned from 400 T0 images. Full recomputation must re-learn them from the 128-image T1 subset, and it loses about 3 dB there (V\*-owned 29.7 vs 32.6 dB).
  - This advantage is specific to the **limited T1 data budget** used here. The formal batch gives full recomputation all 400 T1 images.
- **Selective is not free.** Unchanged surfaces **inside** the re-learned units are worse than frozen (+21% MSE), because they are now learned from 128 images instead of 400.

## State preservation

- **Units changed:** exactly D\*. The 9 other units have bit-identical parameter digests.
- **Composed output changes, selective vs frozen:** 1,478,240 pixels, exactly the predicted support:
  - 1,468,459 pixels owned by D\* units;
  - 9,781 pixels in the PU bands of V\* units;
  - **0 outside** the predicted support.

## Recompute cost (`03_recompute_cost.png`)

| | selective (8 units) | full (17 units) | ratio |
|---|---|---|---|
| reconstruction wall-clock (incl. data setup) | 68.0 min | 89.8 min | **0.76** |
| median epoch time | 14.9 s | 18.8 s | 0.79 |
| trained parameters | 5.28 M | 11.59 M | 0.46 |
| share of T1 training pixels owned by the trained units | 39% | 100% | 0.39 |

- **These are recompute times**, i.e. how long it takes to bring the learned state up to date after the edit. That is where selective and full differ.
- **Frame rendering (inference) time does not differ.** After recomputation, both arms are the same 17-unit composed model, and every visible pixel is evaluated by its owner.
  - Measured on 1024² views (PyTorch prototype, under PU): frozen 0.52 s/view, selective 0.41 s, full 0.44 s.
- **Not measured: incremental re-rendering for a fixed camera.** Selective recomputation changed exactly the predicted 38% of the pixels (1,478,240 / 3,858,780), so only those pixels would need re-evaluation; full recomputation changes 100%. Only this pixel share is known; no time has been measured.
- **The measured ratio (0.76) is conservative.** The unchanged trainer still evaluates the frozen units' forward pass on their pixels, and it validates every epoch. A trainer that only visits the dirty units' samples would approach the parameter/pixel shares (0.39–0.46). That trainer has not been built or measured.
- **Conditions:** both runs overlapped the same concurrent CPU render, so the **ratio** is the meaningful number, not the absolute times.
- **Not included:** the oracle's own cost (finding D\*) and data generation.

## Figures

- `01_meeting_comparison.png`:
  - held-out T1 view 6, showing T0 reference, T1 reference, frozen, selective, full recompute and the three error maps (same scale, 0–0.08);
  - a crop at the strongest ground-truth change.
  - The frozen model keeps B's old **red reflection and shadow ghost** on the sand plate. Selective and full both remove it.
  - The view and crop were chosen from the references only.
- `02_mask_and_regions.png`: the updated-unit mask, and region MSE for the three arms.
- `03_recompute_cost.png`: wall-clock, epoch time and trained parameters.

## Post-hoc analysis: is the frozen error just out-of-distribution? (`ood_split_posthoc.json`)

This analysis was **not predeclared**. It was added after a user question on 2026-10-19.

- **Script:** `experiments/rna_selective_reconstruction_lego/b4_smoke_ood_split.py`, run on the same views.
- **Region:** physically changed A surfaces, split three ways using the paired T0/T1 references.
- **Metric:** display MSE.

| part | pixels | frozen | selective | full | share of frozen error |
|---|---|---|---|---|---|
| (a) changed, **visibility same as T0**: inputs (position, view, light, visibility) are in-distribution | 229 k | 0.0042 | 0.0007 | 0.0007 | **63%** |
| (b) visibility changed (new shadow / unshadow): the selected output head was never trained there | 58 k | 0.0078 | 0.0006 | 0.0005 | 29% |
| (c) A pixels not corresponded to the same T0 view (includes surfaces never seen at T0, e.g. under B's old footprint) | 70 k | 0.0017 | 0.0003 | 0.0004 | 8% |

- **(b) and (c), about 37%, are out-of-distribution or extrapolation error.**
  - (c) also contains surfaces that other T0 cameras did see.
- **(a), the largest part, is not out-of-distribution.**
  - The query inputs are exactly those the T0 model was trained on.
  - The correct output changed because the edit changed the indirect light. The model's inputs carry no scene configuration, so it cannot see this change. This matches worklogs 24–25 (query inputs identical at stationary receivers).
  - This is target shift: better generalisation cannot fix it. The owning units' learned state has to be recomputed.
- **Selective and full recomputation repair all three parts to the same level.**

## Limits

- **Smoke budget:**
  - 128 T1 images (formal: 400);
  - one seed;
  - oracle target selection, not Mechanism 1.
- **Pilot amendment:** the pilot's P4 identity criterion failed as written. The run proceeded under a post-hoc amendment (b4_v1.1, user decision).
- **Pending in the formal batch:**
  - full-data parity;
  - original-RNA controls;
  - cost under exclusive conditions.
