# Worklog — Compact Spatio-Angular HIGH Transport Representation and SSS Correctness Closure (2026-11-29 – 2026-11-30)

**Batch class.** Regular numbered batch (WL116). It opens a new representation hypothesis: a compact joint spatial-angular HIGH representation. Its mechanism is angular / spatio-angular, which WL115 declared outside its own scope, so the batch is not an evidence-gap follow-up of WL115. Numbered after WL115 on `ecro_lr3_adapter`.

**Owner brief.** "ReST-GI — WL116: Compact Spatio-Angular HIGH Transport Representation and SSS Correctness Closure".

**Outcome in one line.** The frozen Stage A adequacy rule stopped the batch (**STAGE_A_NOT_ADEQUATE**). No representation was selected, nothing was trained, and Stages B–H were not run.

**Locations.**
- Code: `experiments/ecro_sa116/`. Protocol `protocol/sa116.json` (rules for Stages A–H frozen at `58bef2cb`).
- Evidence run raw results: `results/ecro_sa116/vislab70/` (pulled from the server).
- Local partial first run: `results/ecro_sa116/primary/`.
- Reviewer package: `evaluation/116/` (manifest with sha256, `index.html`).

## 1. Preserved state

Unchanged by this batch:
- **Verdicts.** WL114 H1 = INCONCLUSIVE; WL115 H2 = INCONCLUSIVE; Mandatory SSS Gate = NOT_RESOLVED.
- **CAR-16.** Experimental, not adopted.
- **R3 / R9.** NOT_RUN.
- **Target and contracts.** The qualified full-depth target (camera events 3–24), ER / SDM, physical LOW, source-independent linear response and the approved 3 % gate.
- **Checkpoints.** B1 / B2 and CAR1 / CAR2, all unchanged.
- **WL114A / WL114B.** Not touched.

## 2. Design (protocol committed before any WL116 evidence: `58bef2cb`)

**Evidence classes.**

| Class | Content | Role |
|---|---|---|
| SELECTION | Unchanged from WL115 | The only class used for Stage A / B |
| HELD_SEEN / FRESH | WL115 configurations | Held-out regression evidence |
| FRESH2 | New: N9 patch edge, N10 patch corner, N11 3 mm, N12 35 mm, N13 95 mm, SEQ_F (slide across x = 1.00, 3 / 40 / 100 mm, re-contact, revisits) | Primary independent evidence (seed family 11616000) |

**Stage A (physical adequacy, SELECTION).**
- **Joint construction J on the CAR-16 support.** 16 × 16 cells × 64 bins × 8 × 8 angular sub-bins, n = 64 per slot.
  - Ka = 8 is the one predeclared level beyond WL115 A2's 4 × 4.
  - Every coarser spatial (16 → 4) and angular (8 → 4 → 1) level is an exact sum-pooling of the same samples.
  - Sums are kept per launch parity, giving two independent half tables.
- **Arms.**

  | Arm | Definition | Role |
  |---|---|---|
  | PC4 | Dense 4 × 4 | A |
  | CAR | WL115 blend, nested | B |
  | J4_1 / J4_4 / J4_8 | Support at 4 × 4 cells with Ka = 1 / 4 / 8 sub-bins | C: angular only |
  | J16_1 / J16_4 / J16_8 | Support at 16 × 16 cells with Ka = 1 / 4 / 8 | D: J16_1 spatial only, J16_8 joint |
  | CARA4 / CARA8 | CAR blend with explicit sub-bins | Deployable-form joint |
  | Q16_1 / Q16_4 | Camera-conditioned, capture views only | E: upper bound |
  | J16_8h0 / J16_8h1 | Parity half tables, capture views only | Estimator noise |

- **Frozen decision.** JOINT_ADEQUATE requires J16_8 to pass the full approved static gate at ≥ 90 % of the contact-valid SELECTION views, and to pass R7 at every tracked view. FORM_ADEQUATE is the same rule for CARA8. PROCEED requires both; otherwise the learned path stops and the mechanism is labelled by a frozen rule.

**Stages B–H** were frozen in the same protocol but were not reached:
- B: the compact class CARM (CAR blend × geometry-only within-bin modulation), the coefficient ladder J = 2…16, and a mechanical selection rule s1–s5 including a source-transfer test;
- C: independent criteria C1–C7;
- D: CAM1 / CAM2 matched to CAR1 / CAR2 / B1 / B2 and the H3 rule;
- E / F: static, dynamic and source-response rules;
- H: cost acceptance E1–E4.

**Design disclosure (in the protocol).** Before the protocol was frozen, the WL115 A2 SELECTION construction and the WL115 capture counts were inspected. On the lowest sphere patches, the query-weighted within-bin profile falls near-linearly along the bin's z coordinate (fz quarters 1.046 / 1.013 / 0.984 / 0.958). Floor patches are flat. This informed the z-first ladder.

**Focused tests** (written before any evidence):
- T1–T7 pass on the dev root and on the server (`tests116_A`). They cover nesting / addressing, within-bin coordinates, the `mod` lookup against host evaluation, linearity / non-negativity, `pca` at Ka = 1 equalling `pc`, basis fitting, and capture statement identity with tracer115.
- D1–D5 pass on the dev root with a forced rung.

## 3. Execution record (facts, including the incidents)

**Local first run (RTX 5080), 2026-11-29 23:52 to 2026-11-30 01:41.**

1. **First chain: VRAM paging.** The construction launch group of 16 patches at b = 2 needs about 13.6 GB and paged on the 16 GB WDDM card (the first chunk took 35 s, the second did not finish within 10 min).
   - Probe: 8 patches peak at 7.6 GB, and an 84-patch support takes 223 s.
   - Fix `dd5ea3e` (execution only): chunk 16 → 8.
2. **Constructions and capture.** All 11 SELECTION joint constructions and the 8 captures completed. Mean GPU utilisation during the constructions was about 44 %, limited by the per-launch host transfers in the unchanged tracer114 / A2 construction code.
3. **Local streams failed.** They hit a CUDA OOM at the second geometry while a DEV smoke of the Stage C code shared the card.
   - Execution fix (`351bd7d`): release Dr.Jit memory between geometries.
4. **Owner decision (2026-11-30 ~01:35).** Move the batch to vislab70 (RTX 3090, GPU 0) so the PC could be off overnight, and push the branch for code sync.
   - The local chain was stopped (recorded in its `status.txt`).
   - About 36 GB of WL114 / WL115 inputs were sent to the server (file counts, sizes and file-list hashes verified equal).
   - Missing at first: `results/ecro_material100/configs.json`; the first server chain failed `testsA` until it was copied.
5. **Training-initialisation incompatibility (detected before any training).**
   - The server's torch 2.3.1 initialises ECRO-CAR differently from the local torch 2.7.1 that trained B1 / B2 / CAR1 / CAR2.
   - Fix `ee181bf` (execution only): `initD116.py` writes the CAM1 / CAM2 initial state dicts for every rung with the controls' torch. On the server, the loaded hashes equal the CAR / B initialisation for all 18 files.
   - This path was never reached.
6. **Cross-machine reproduction.** The server re-ran Stage A from the start with the same seeds. All 11 joint constructions are **bit-identical** to the local run: equal counts, sums differ by 0.0 (`cross_machine_joint_construction_check.json`).
   - The server's LOW readouts are paired with the WL114 references, which were rendered locally.
7. **Server timings (vislab70 RTX 3090, other GPU used by another project, untouched).**
   - Constructions: 5,738 s total for 11 (485–600 s each; about 2.2× the 5080).
   - Captures: 1,642 s for 8.
   - Streams: 98 streams at about 30 s each.
   - Analysis: 7.5 min.
   - Mean GPU 0 utilisation: about 42 %.
8. **Chain end.** The chain ran without manual gates and stopped at 04:52 (server clock) on the frozen Stage A rule.
9. **Process mistakes (no effect on evidence).**
   - Twice a wait condition matched an earlier status line (`FAILED conA`, `STAGE A DONE`) and returned immediately.
   - `chain116.sh` itself was never edited while running.

## 4. Stage A results (SELECTION, 48 contact-valid views, full depth; `stageA_decision.json`)

| Arm | Views passing the full gate | R1L failing windows | Mean near bias | Ring 0–10 cm \|bias\| | Lifted near \|bias\| | R4 pass | R5a RMSE pass | R7 |
|---|---|---|---|---|---|---|---|---|
| PC4 (dense 4×4) | 0 | 13,848 | +1.61 % | 5.50 % | 3.56 % | 16 | 48 | fail |
| CAR (WL115 blend) | 11 | 2,675 | +2.39 % | 3.62 % | 2.23 % | 13 | 48 | pass |
| J4_4 (angular only) | 0 | 9,106 | +0.51 % | 4.35 % | 2.69 % | 32 | 48 | fail |
| J4_8 (angular only) | 0 | 9,641 | +0.13 % | 4.09 % | 2.38 % | 31 | 39 | fail |
| J16_1 (spatial only) | 11 | 2,667 | +2.38 % | 3.62 % | 2.23 % | 13 | 48 | pass |
| J16_4 (joint) | 19 | 277 | +0.94 % | 1.84 % | 0.88 % | 44 | 35 | pass |
| **J16_8 (joint, Ka = 8)** | **0** | 4,845 | **+0.46 %** | **1.47 %** | **0.44 %** | **45** | **1** | pass |
| CARA4 | 22 | 264 | +0.94 % | 1.84 % | 0.88 % | 44 | 44 | pass |
| CARA8 | 0 | 4,390 | +0.47 % | 1.47 % | 0.44 % | 45 | 1 | pass |

All arms pass R1 / R2 / R3 bias at nearly every view. J16_8 passes R1 48 / 48 and R2 48 / 48.

**Capture views (8):**

| Arm | Full-gate passes | R1L failing windows | Mean near bias |
|---|---|---|---|
| Q16_1 (camera-conditioned) | 8 / 8 | 0 | +0.07 % |
| Q16_4 (camera-conditioned) | 8 / 8 | 0 | +0.03 % |
| J16_4 | 3 / 8 | 27 | +0.98 % |
| J16_8 | 0 / 8 | 182 | +0.52 % |
| J16_8 half tables | 0 / 8 | 572 / 720 | |

**Attribution relative to J4_1** (nested decomposition):
- **Ka = 4.** R1L windows: spatial −11,333, angular −4,894, joint −13,723 (interaction +2,504). Near bias: spatial +0.75 pp, angular −1.13 pp, joint −0.69 pp.
- **Ka = 8.** The angular part of the bias grows to −1.50 pp and the joint ring-0 reduction to −4.06 pp. The joint R1L reduction falls to −9,155, because the Ka = 8 arm's failing windows rise (see below).

**Query distribution (capture counts, light independent).**
- About 39 % of support queries fall on the sphere support patches and 61 % on the floor.
- The camera-conditioned / uniform 16 × 16 × 4 × 4 difference is +0.6 to +0.9 % in the first three within-bin fz quarters, with a query-weighted mean of about +0.6 %.

**R7.**
- Every 16 × 16 arm and CAR pass every tracked SELECTION view. For example, J16_8 SEQ_A slopes are 1.007 and 1.011.
- PC4 and the 4 × 4 angular-only arms fail (PC4 SEQ_A V0 slope 1.12).

**Frozen decision: STOP.**

| Item | Result |
|---|---|
| JOINT_ADEQUATE | false (J16_8 passes 0 of 48, against a requirement of 44) |
| FORM_ADEQUATE | false |
| Mechanism label (frozen rule) | MEASURE_LIMIT_REMAINS_AT_TESTED_RESOLUTION (Q16_4 passes 8 / 8 capture views, J16_8 0) |

The learned path stopped. Stages B–H, R9 and R3 were NOT_RUN.

## 5. Post hoc diagnostic (after the frozen decision; descriptive; changes no verdict)

The question: does table (estimator) noise explain the J16_8 failing classes? `posthocA116.py` compares the pooled J16_8 table (n = 64 per slot) with its two independent half tables (n = 32) at the 8 capture views (`posthoc_stageA_table_noise.json`).

| Quantity | Result | What pure estimator noise predicts |
|---|---|---|
| Silhouette relative RMSE, pooled | 0.63–1.20 % | — |
| Silhouette relative RMSE, half tables | 0.80–1.94 % | — |
| Half / pooled ratio (median) | **1.40** | √2 = 1.41 |
| Silhouette bias, J16_8 | ≤ 0.09 % | ≈ 0 |
| R1L failing windows: pooled / halves | 182 / 572 / 720 | more failing windows for the halves |
| R1L failing windows: J16_4 (n = 256 per slot) | 27 | — |

The residual maps show the J16_8 error concentrated on the lower sphere silhouette arc (`stageA_F0_V0_…png`).

**Reading.**
- The two classes that make J16_8 fail are R5a RMSE (fails at 47 / 48 views) and R1L. Their behaviour matches frozen table noise of the 8 × 8 sub-bin table at the tested sample count.
- The bias classes improve monotonically with angular refinement: near +0.46 %, ring 1.47 %, lifted 0.44 %, R4 45 / 48.
- The frozen mechanism label (measure limit) is therefore **not separable from estimator noise** in this batch.

This is an interpretation. The frozen verdict stands.

## 6. Final report

### Implementation Fact
All work is experiment-local in `experiments/ecro_sa116/`; no shared or production file was edited.
- Stage A–B: the joint K × Ka construction over patch chunks, the camera-conditioned capture at (16 × 16, bin, 4 × 4), continuous within-bin coordinates, the compact `mod` readout (CAR blend × geometry-only hat / sub-bin modulation), and the Stage A / B analyses.
- Stage C–H: the code, chains and tests, committed before any of their evidence but not run.
- Post hoc: the noise diagnostic, figures and package.

### Measurement
- **Spatial refinement** of the support (16 × 16) removes most localised error (R1L 13,848 → 2,667) and fixes R7.
- **Adding 4 × 4 angular sub-bins** removes most of the remainder (277 windows). Near bias goes 2.38 → 0.94 %, ring 3.6 → 1.8 %, lifted 2.2 → 0.9 %, R4 13 → 44 views. 19–22 of 48 views pass the full gate.
- **At 8 × 8 sub-bins** (n = 64 per slot) the biases improve further (near +0.46 %, ring 1.47 %, lifted 0.44 %, R4 45 / 48). However, R1L windows (4,845) and silhouette RMSE (R5a fails at 47 / 48) worsen, so 0 views pass.
- **The camera-conditioned measure** passes all 8 capture views at Ka = 1 and Ka = 4.
- **Construction is deterministic across machines:** RTX 5080 vs 3090 are bit-identical.

### Observation
- The angular residual is a bias that decreases with angular resolution.
- The failing classes at the finest level scale like √2 between half and pooled tables (post hoc).

### Interpretation (bounded to this SSS family, one light per configuration, SELECTION only)
- Additional camera-independent directional information (sub-bins) resolves most of the angular bias. This supports WL115 A2's angular-measure attribution at a larger, geometry-determined support.
- At the tested sample budget, the explicit Ka = 8 oracle is estimator-noise-limited in the localised and silhouette classes.
- So whether a camera-independent joint table **can** satisfy the full contract remains **undetermined**:
  - J16_4 / CARA4 pass 19–22 of 48;
  - J16_8 has the best biases but the noisiest table.

### Unresolved Question
- Would a J16_8-level (or compact) camera-independent table with lower estimator noise pass the full contract at ≥ 90 % of views? This would need a larger per-slot sample budget or a noise-aware projection. Either would change the frozen Stage A construction, so it is an owner decision (amendment or new batch).
- Physical compressibility, source-transfer of a geometry-only modulation, learned reproduction, independent / dynamic / source-response validation and cost: all NOT_RUN.

### Architecture Verdict

| Question | Classification |
|---|---|
| Joint physical information adequacy | **NOT ADEQUATE under the frozen rule.** Post hoc: confounded by estimator noise at Ka = 8; bias classes support angular information. |
| Compact physical representation adequacy | NOT_RUN |
| Source-independent operator compatibility | NOT_RUN (contract implemented and unit-tested only) |
| Learned representation adequacy | NOT_RUN |
| Static / dynamic correctness | NOT_RUN for learned. Oracle R7 passes for every 16 × 16 arm. |
| Generalisation (R9) / R3 equal-time | NOT_RUN |
| Practical runtime viability | NOT_RUN |

- **Mandatory SSS Gate: NOT_RESOLVED** (unchanged).
- No representation is selected, qualified or adopted. The CARM class remains an untested, experimental design.

**Completion questions.**
- *Can the full-depth HIGH response be represented as a compact, camera-independent spatio-angular representation?* Not answered. The batch stopped before compression because the explicit joint oracle did not meet the frozen adequacy rule.
- *Can learned ECRO reproduce it?* Not tested.

### Reproducibility
- **Commits.**
  - `58bef2cb`: protocol + Stage A, before any evidence.
  - `dd5ea3e`: chunk fix.
  - `1b2403a8`: Stage B code.
  - `351bd7d8`: Stage C–H code, memory release, interpreter override.
  - `ee181bf`: init files for a different torch build.
  - This worklog commit: post hoc script, package script, figures, docs.
- **Seeds.** `common116.py`: J SELECTION 11610000 + 100 i (chunk: seed × 16 + c); capture 11615000 + 10 vi; WL114 reference seeds for the readouts.
- **Machines.**
  - Evidence: vislab70 RTX 3090, Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.3.1.
  - Development, the partial first run and analysis: local RTX 5080, Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.7.1.
- **Data locations.**
  - Raw Stage A streams / analyses: `results/ecro_sa116/vislab70/`.
  - Joint constructions (30 GB) and captures (5 GB): on the server at `~/rest_sa116/repo/results/ecro_sa116/primary`. The constructions are also local and bit-identical, in `results/ecro_sa116/primary/stageA/conJ`.
- **Reviewer package.** `evaluation/116/`: 10 figures, the decision / metrics / queries / post hoc / cross-machine JSONs, and a manifest with the sha256 of every raw file.
