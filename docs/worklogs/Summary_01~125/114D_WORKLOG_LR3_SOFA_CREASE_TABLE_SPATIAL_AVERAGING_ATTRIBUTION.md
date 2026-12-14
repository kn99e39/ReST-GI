# Worklog — LR3 Sofa-Crease Dark Line: Table Spatial-Averaging Attribution (WL114D) (2026-12-02)

**Batch class.** WL114D is a suffix diagnostic of WL114C.
- **Trigger.** The owner looked at the WL114C signed-residual figure and pointed out an error inside the sofa shadow. They then corrected the first in-session reading: "간접광이 특히 밝아지는게 아니라 오히려 더 어둡게 나오는데?".
- **Approval.** The owner approved recording the follow-up as WL114D on 2026-12-02 ("114D로 두자").
- **Question.** Where does the false dark line in the LR3 sofa creases come from? It appears in the WL114C full-depth oracle readout and in learned ECRO.

**Preserved verdicts.** WL114C and its verdicts are unchanged: VDEN stable 6 / 6, H1-LR3 SUPPORTED 3 / 3, reproduction REPRODUCED 3 / 3, recipe NOT ELIGIBLE. Nothing is adopted.

**Status of the evidence.**
- This is an exploratory attribution with no frozen protocol. Each step was designed after the previous one's result:
  - the CPU decomposition led to the GPU table-vs-pointwise diagnostic;
  - its distance result led to the spatial / angular split.
- The pixel groups were fixed before any WL114D measurement.
- Two post hoc analyses are labelled where they appear:
  - the split-half control, prompted by a selection-bias finding;
  - the sofa-only robustness check, prompted by non-sofa pixels in the groups.

## 1. Provenance

| Item | Value |
|---|---|
| Commits | `3a010537`: code, worklog, reviewer package and roadmap entry, all committed after the measurements (no freeze commit, since there is no protocol). A follow-up commit adds this row. |
| Code | [`experiments/ecro_lr3_114d/`](../../experiments/ecro_lr3_114d/): `groups114d.py`, `decompose114d.py`, `diag_crease.py`, `agg114d.py`, `diag_split114d.py`, `agg_split114d.py`, `robust114d.py`, `fig114d.py`. The WL114A tracer `pt114a.py` was used unchanged. |
| Frozen inputs (read only) | WL114C `results/ecro_lr3_114c/analysis/wl114c_maps.npz` and `eval/oracle_F_spp512_h{0,1}.npz`; WL114A `primary/eval/oracle_D6_spp512_h{0,1}.npz`, `oracle_tables.npz` (`B_D6`), `qual/a2_halves.npz` and `qual/deep96_h{0,1}.npz`. sha256 values are in the reviewer manifest. |
| GPU runs | Local RTX 5080, Mitsuba 3.6.4 / Dr.Jit 1.0.5, `cuda_ad_rgb` (TransGI venv); local `scene_transgi.xml`. `diag_crease.py` finished at 20:14 KST (trace 6.7 s); `diag_split114d.py` finished at about 20:22 (trace 14.5 s). Peak extra GPU memory was about 1.1 GB. |
| GPU sharing | On the owner's request, the WL114 denoiser session (another machine, running jobs on this PC over SSH) paused its reference job and ended a timing smoke to free memory. Its `train_r114.py R3C 2` kept running, so both runs were compute-contended. Results are deterministic per seed and unaffected; the timings are not evidence. |
| CPU analysis | `rest_rt117_venv` (numpy, scipy, matplotlib) |
| Raw results | `results/ecro_lr3_114d/` (gitignored; sha256 in the manifest) |
| Reviewer package | [`evaluation/114D/`](../../evaluation/114D/): `index.html`, `index.pdf`, `manifest.json`, four figures |

## 2. Pixel groups

`groups114d.py` defines the groups.
- **Crease s.** The residual is r = oracle_F − Ref-65 GI (RGB mean). s is the set of pixels below the 0.5th percentile of r inside rows 140–260 and columns 80–500.
- **Group 1, "vertical gap".** Crease pixels with y < 225: 152 px.
- **Group 3, "seat crease".** Crease pixels with y ≥ 225: 694 px.
- **Group 2, "ring".** Pixels 4–10 px from s inside the box. The GPU runs use a fixed random sample of 1,500 of them.
- **Caveat.** The percentile rule also catches a few non-sofa pixels:
  - group 1: 27 px on the vase / wall edge (x ≥ 450) and 16 px at x < 250;
  - group 3: 10 px outside 150 ≤ x < 400.
  - §6 repeats the key results on sofa-only subsets.

## 3. Step 1 — GI components at the crease (CPU, existing renders)

**Ratio used.** Crease / ring ratio = mean over a group / mean over that group's own 4–10 px ring. A value of 1 means no line.

**Selection bias found.** The first, in-sample pass showed the table-readout e2 7 % below the physical e2 in the seat crease (z ≈ −10 per pixel). The cause is selection bias:
- The groups were selected on the oracle_F readout.
- That readout shares its noise, seeds 5001 / 5002, with its own e2.
- Pixels with negative e2 noise were therefore preferentially selected.

**Split-half control (post hoc).**
- Select the crease on one readout half with the same rule, and measure the readout terms on the other half.
- The physical renders use independent seeds and both halves.
- On the selection half, the readout e2 ratio is 0.59–0.77. On the measurement half, it matches physical e2 to 1–2 %.

Split-half crease / ring ratios. Each cell gives selection on half 0 / selection on half 1.

| Component | Vertical gap | Seat crease |
|---|---|---|
| Ref-65 total GI | 1.00 / 0.98 | 1.05 / 1.09 |
| Physical deep96 e2 (camera event 2) | 0.72 / 0.71 | 0.81 / 0.88 |
| Physical deep96, events ≥ 3 | 1.10 / 1.08 | 1.13 / 1.15 |
| Physical D6, events 3–6 (`a2_halves`) | 1.03 / 1.00 | 1.08 / 1.13 |
| Table readout e2 (measurement half) | 0.71 / 0.71 | 0.81 / 0.88 |
| D6 table hl (events 3–6) | 0.78 / 0.76 | 0.81 / 0.85 |
| Full-depth table hl | 0.83 / 0.81 | 0.82 / 0.85 |

**What the table shows.**
- In the references the crease is roughly flat in total GI: e2 drops, and physical events ≥ 3 rise and compensate.
- Only the table term hl darkens.
- In absolute terms on the measurement half, at the crease, the D6 table hl is 0.174–0.187 and the physical D6 events 3–6 are 0.243–0.256: the table is 27–29 % low.

## 4. Step 2 — table vs pointwise radiance at the second vertex (GPU, `diag_crease.py`)

**Method.**
- Per camera path at the group pixels, 1,024 spp with fresh seeds 1146001…, independent of the selection noise.
- Compared quantities:
  - the D6 table value used by the readout, thr × B_D6[pid(v2), bin(v2 → v1)];
  - a pointwise estimate of the same quantity: camera events 3–6 leaving v2 toward v1, traced from v2 with `pt114a.trace`.
- Uncertainty: standard error over 16 independent launches.

| Group | Table hl | Pointwise | Pointwise / table |
|---|---|---|---|
| Vertical gap | 0.169 | 0.250 | 1.478 ± 0.011 |
| Seat crease | 0.173 | 0.241 | 1.394 ± 0.005 |
| Ring sample | 0.220 | 0.229 | 1.040 ± 0.003 |

Both values reproduce the existing renders: table hl 0.169 / 0.172, pointwise 0.252 / 0.243.

**By the v1–v2 segment length.** Each cell gives pointwise / table, with the share of the group's deficit in parentheses.

| Group | < 1 cm | 1–3 cm | 3–10 cm | 10–30 cm | > 30 cm |
|---|---|---|---|---|---|
| Vertical gap | 2.06 (0.16) | 2.80 (0.54) | 2.41 (0.24) | 1.25 (0.04) | 1.02 (0.02) |
| Seat crease | 1.72 (0.23) | 1.92 (0.37) | 1.98 (0.32) | 1.52 (0.08) | 1.00 (0.00) |
| Ring sample | 0.62 (−0.03) | 1.06 (0.01) | 1.26 (0.22) | 1.24 (0.52) | 1.01 (0.28) |

- 94 % (vertical gap) and 92 % (seat crease) of the deficit come from paths whose second vertex lies within 10 cm of the camera point.
- Beyond 30 cm the table is correct.
- Same-patch second vertices are negligible (< 0.3 % of samples).
- In the vertical gap, 44 % of second vertices lie on another patch of the same sofa object (ratio 2.5). In the seat crease, most lie on other objects (ratio 1.36).

## 5. Step 3 — spatial vs angular averaging (GPU, `diag_split114d.py`)

**Method.**
- The same camera-path construction, with fresh seeds 1146002….
- Four one-probe estimates of the radiance leaving v2's patch toward v1, all with the table's own probe estimator (`field_components` semantics):
  - origin p + 2 mm·w, direction −w;
  - the hit must lie within 1 mm of p;
  - w must point above the patch plane;
  - probe events 2–5, maximum depth 5.
- Each estimate is compared with the D6 table on the same accepted samples.

**Estimates.**
- **E:** exact point v2, exact direction.
- **A:** exact point, direction resampled uniformly within its bin.
- **S:** point resampled uniformly on v2's patch, exact direction.
- **B:** both resampled. This is the table's definition, so B is a consistency check.

| Group | E | A | S | B | Acceptance |
|---|---|---|---|---|---|
| Vertical gap | 1.475 ± 0.010 | 1.476 ± 0.012 | 1.007 ± 0.010 | 0.982 ± 0.008 | 0.95–0.99 |
| Seat crease | 1.398 ± 0.005 | 1.376 ± 0.004 | 1.000 ± 0.004 | 0.993 ± 0.005 | 0.96–0.99 |
| Ring sample | 1.036 ± 0.002 | 1.040 ± 0.002 | 1.004 ± 0.002 | 1.000 ± 0.002 | 0.99–1.00 |

**Reading.**
- E agrees with the camera continuation of step 2 (1.475 vs 1.478; 1.398 vs 1.394).
- Averaging the direction over the 64-bin cell (A) leaves E unchanged in every distance bucket.
- Averaging the point over the patch (S) reproduces the table everywhere, including at 1.8–2.7× in the < 10 cm buckets.
- B matches the table within 1–2 %.

## 6. Robustness: sofa-only subsets (post hoc)

**Subsets.** Group 1 restricted to 250 ≤ x < 300 (109 px) and group 3 to 150 ≤ x < 400 (684 px).

| Group | Pointwise / table | Deficit share < 10 cm | E | A | S | B |
|---|---|---|---|---|---|---|
| Vertical gap, sofa only | 1.56 | 0.93 | 1.55 | 1.56 | 1.01 | 0.98 |
| Seat crease, sofa only | 1.40 | 0.92 | 1.40 | 1.38 | 1.00 | 0.99 |

The crease / ring ratios of the subsets are:

| Component | Vertical gap | Seat crease |
|---|---|---|
| Ref-65 total GI | 0.95 | 1.05 |
| Physical D6, events 3–6 | 0.99 | 1.06 |
| D6 table hl (each readout half) | 0.67 | 0.80 |

The hl values here are in-sample, since the pixels were selected on the mean of both readout halves. Conclusions are unchanged.

## 7. Result

**Main finding.** The dark line is a spatial-resolution artefact of the patch table.
- The (object, face class, 25 cm cell) patch stores one value per direction bin.
- At a crease, the camera path's second vertex usually lies within 10 cm of the camera point, on the facing cushion or seat.
- There, the radiance leaving toward the camera point is 1.4–2.8× the patch average in the same direction.
- The readout substitutes the average. Learned ECRO reproduces the oracle table (WL114C: learned vs oracle 0.0028–0.0033; spatial correlation at this crease 0.985–0.988), so it inherits the artefact.

**What is excluded.**
- direction binning (A = E);
- the table's probe estimator and acceptance (B = T within 1–2 %; probe counts about 250 / 256 per bin, no empty bins);
- path depth: D6 and full depth both show the line, while the physical renders at both depths do not;
- learning;
- e2, which is exact; its apparent crease deficit was selection bias.

**Inferred, not measured separately.** Why points near the crease send more light toward the camera point. The likely reason is light exchanged between the two facing surfaces, which the far part of the same 25 cm patch does not receive in the same direction.

**Relation to earlier work (factual).** WL113 / WL115 measured the same class of limitation on the SSS fixture: spatial patch resolution near contacts. There, contact-adaptive refinement (CAR-16) removed most of the localised error. Whether it does so on LR3 is not tested here.

## 8. Limits and open points

- One scene (LR3) and one view.
- The decomposition used the D6 oracle table. The full-depth table and learned arms show the same crease ratios, but steps 2–3 were not repeated for them.
- The crease pixels are about 0.4 % of the image. The image-level metric effect was not separately quantified.
- No correction was implemented or tested. Nothing is adopted.

**Session note.** The first in-session explanation was wrong. It said the reference crease is a bright concave peak that the table smooths. It compared crease pixels with the global image mean, using pixels selected by the most negative residual. The owner's correction led to the local-neighbourhood comparison used here.

## 9. Artifacts

- [`evaluation/114D/index.html`](../../evaluation/114D/index.html) and its PDF rendering `index.pdf`.
- Figures:
  - `living_room_3_sofa_crease_gi_crops_ref65_oracle_learned_physical_and_pixel_groups.png`: crops with a shared tonemap, signed residuals on one absolute scale (±0.24), and the pixel groups;
  - `living_room_3_sofa_crease_over_ring_ratio_by_gi_component_split_half.png`: the step 1 split-half ratios;
  - `living_room_3_sofa_crease_pointwise_over_table_by_v1_v2_distance.png`: step 2;
  - `living_room_3_sofa_crease_spatial_vs_angular_averaging_ratio_to_table.png`: step 3.
- Machine-readable results: `decompose114d.json`, `agg114d.json`, `agg_split114d.json` and `robust114d.json`, copied into the package. The raw sample files stay in `results/ecro_lr3_114d/`.
