# Worklog — BMW27 with Glass, H2 Preview Run (2026-12-17 – 2026-12-18)

Follow-up of WL132, requested by the research owner on 2026-12-17: train the H2 representation with one seed for 3,000 steps on BMW27
**with** glass, on LabServer69, and deliver only the rendered images. The number 132A (dependent follow-up) was chosen by the agent.

This is a preview run. It had no frozen protocol, no acceptance criteria and no scalar control, so it gives no verdict. It does not change
any WL132 result. WL132's Stage F (BMW27 **without** glass) was not run.

## Result

**The training failed.** The output fell below 5 % of the target at step 76 and did not recover. The unchanged stop rule (1,000
consecutive dead steps) ended the run at step 1,075, so the requested 3,000 steps were not reached. All images come from that model.

| Validation (8 items) | Step 0 | Step 500 | Step 1,000 | Step 1,075 |
|---|---|---|---|---|
| Relative L1 error, single flight + tail | 1.820 | 1.002 | 1.002 | 1.006 |
| Predicted / target light | 1.056 | 0.005 | 0.010 | 0.020 |

A model that always predicts zero has a relative L1 error of 1.0.

**The full images still look close to the reference. This is not evidence of learning.** Emission and bounces 1 and 2 are ray traced; only
the light from bounce 3 on comes from the model, and that part is small in this scene:

| Camera | Learned part, share of the reference image | H2 amount / reference amount | Display RMSE, full image |
|---|---|---|---|
| 1 | 0.8 % | 1.4 % | 0.076 |
| 2 | 0.5 % | 2.1 % | 0.061 |
| 3 | 0.5 % | 3.6 % | 0.026 |
| 4 | 2.3 % | 1.1 % | 0.033 |
| 5 (headlight) | 9.9 % | 0.1 % | 0.200 |
| 6 | 0.7 % | 1.2 % | 0.076 |

- In camera 5 the inside of the headlight reflector is bright in the reference and black in the H2 frame.
- The speckle on the car paint also appears in the reference. It is probably sampling noise of the ray-traced part (H2 frames 1,024 spp,
  reference 4,096 spp). It contributes to the display RMSE, so that number does not measure the learned part.

Images: `evaluation/132A/` (`all_cameras_comparison.png` first). All error maps use one absolute scale.

## Set-up

- **Scene.** `scene_bmw118b_smooth.xml` (WL118B export, smooth normals), 142 shapes, 8 of them glass; 19,882 patches.
- **Glass.** Glass is not a carrier. Each sheet belongs to free space: a ray is mirrored with the Fresnel probability or goes straight
  on, and shadow rays are attenuated. Training targets, sources, relation rays, H2 frames and the reference all use this one rule.
  - Not modelled: refraction, and lamp light mirrored by glass onto a surface.
  - The rough dielectric headlight parts are treated as smooth sheets without bending (approximation).
- **Glass check** (camera 1, 1,024 spp, against Mitsuba's `path` integrator): mean ratio 0.997 on thin-glass pixels, 0.984 elsewhere. The
  windscreen mostly shows the mirror image of the lamp, so this check is dominated by reflection, not by the view through the glass. The
  headlight glass has only 2 pixels in this view and is not checked.
- **Data.** 128 training and 8 validation items, 4 point lights each; WL114A light rule, seeds and probe estimators; H2 functional source
  and 4 pointwise samples per patch and bin.
- **Trainer.** Same model, loss and VDEN recipe as `train132.py`, evaluated in a cheaper order because `train132.py` was expected not to fit
  on 24 GB at this size. Checked on one LR3 item: loss terms agree to 1.2e-7, parameter gradients to 3.8e-6 (relative). Measured on BMW27:
  2.4 s per step, peak 14.8 GiB.
- **Differences from the WL132 LR3 training.** Targets are scaled by one constant so that the initial prediction matches their sum
  (k = 105.9, WL118B practice; divided out when rendering), and the learning rate follows a cosine over 3,000 steps instead of 24,000.
- **Seed.** 13201. Training time 41 min.

## Observation on the collapse (descriptive, cause not isolated)

- The H2 pointwise loss term (`L_dev`) was 1e3 to 1e5 on the items examined; it was 0.11 on the LR3 check item. The other three loss terms
  were about 1 to 10.
- In the four items examined, 10 of 61 million samples carried 87–100 % of that term. They are probably highlights on near-mirror paint.
- This cannot be the whole explanation: earlier BMW27 trainings without this term (WL118B, WL127A) collapsed as well.

## Status

- The owner declined a second run with limited extreme samples (2026-12-18). No successor is authorised.
- Code: `experiments/ecro_glass132a/`. Model sha256 `c47798245f1ccdfd1c0bfe3e7147d705859e87b95cc0b0896a041227e5f5cad9`.
- Raw data: LabServer69 `~/rest_glass132a` (99 GB, mostly training items). Frames, model and logs are also in the local, gitignored
  `results/glass132a/`.
