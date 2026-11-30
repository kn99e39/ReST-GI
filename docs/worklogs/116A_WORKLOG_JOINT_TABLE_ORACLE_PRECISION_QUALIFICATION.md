# Worklog — WL116A: Oracle Precision Qualification of the WL116 Joint Spatio-Angular Table (2026-11-30)

**Batch class.** Suffix batch of WL116. It is a dependent evidence-gap follow-up: it resolves the estimator-noise confound that stopped WL116 Stage A at the same representation resolution, then would have continued the authorised WL116 Stages B–H. It is not a new architecture hypothesis.

**Owner brief.** "ReST-GI — WL116A" (estimator-precision qualification of the WL116 joint table, with conditional continuation through WL116 Stages B–H).

**Outcome in one line.** The frozen budget rule stopped the batch at Stage A1: **A_PRECISION_UNRESOLVED**.
- At the maximum ladder level N = 1,024 samples per finest slot, 7 of the 8 pilot (view, arm) precision checks pass.
- One fails: P2 of J16_8 at F3_W0, 0.519 % against 0.5 % (1.04× the limit).
- A2 / A3 and the continuation (WL116 Stages B–H) were not run.
- No joint / form adequacy decision exists.

**Locations.**
- Code: `experiments/ecro_sa116/`. Protocol `protocol/sa116a.json`, frozen at `ab314f85` before any WL116A evidence.
- Raw results: `results/ecro_sa116a/primary/`.
- Reviewer package: `evaluation/116A/`, with `index.html` and a manifest holding the sha256 of every raw file.

## 1. Preserved state

Unchanged by this batch:
- **WL116 historical decision.** The protocol (`sa116.json`), evidence and verdict STAGE_A_NOT_ADEQUATE are unchanged. So is the frozen mechanism label MEASURE_LIMIT_REMAINS_AT_TESTED_RESOLUTION, which stays historical and is not a conclusive architecture finding.
- **Other verdicts.** WL114 H1 and WL115 H2 = INCONCLUSIVE; Mandatory SSS Gate = NOT_RESOLVED. CAR-16 stays experimental; R3 / R9 = NOT_RUN.
- **Contracts.** ER / SDM, LOW events 1–2, HIGH events 3–24, the source-independent linear response, camera independence, contact semantics and the approved 3 % gate.
- **Resolution.** No representation resolution was changed: 16 × 16 cells × 64 bins × 8 × 8 sub-bins on the CAR-16 support.

## 2. Design (protocol `ab314f85`, committed before any WL116A evidence)

**A1 planning input.** `a1_116a.py` ran on the WL116 capture views: the pooled n = 64 table against its two independent n = 32 halves (`evaluation/116A/stageA1_planning_from_WL116_capture_views.json`).
- The silhouette RMSE was mostly table noise.
- The table-noise RMSE relative to the R5a limit was predicted at up to 0.98× at n = 256 and 0.49× at n = 1,024.
- The 99th-percentile window noise SD was 1.0–1.8 % at n = 64.
- Per-window systematic estimates were unstable (1-dof) and were used for planning only.
- The SELECTION set was used for this design. FRESH2 was never rendered and never entered the precision calibration or selection.

**Precision rules.** Per view, using the two independent parity half tables of the same level:

| Rule | Quantity | Limit |
|---|---|---|
| P1 | Silhouette table-noise relative RMSE | ≤ 0.5 × the R5a limit (1.10 × PC4 RMSE at that view) |
| P2 | 99th percentile over R1L windows of the pooled-table noise SD (5 × 5 averaged 1-dof estimates) | ≤ 0.5 % (τ / 6) |
| P3 | \|b_h0 − b_h1\| / 2 for the near ROI and every ring | ≤ 0.3 % (τ / 10) |

The rules apply to J16_8 and CARA8.

**Budget ladder and pilot views.**
- Ladder: N ∈ {256, 1,024} per finest slot, maximum 1,024. Accumulation is nested: N = 256 is the WL116 n = 64 sums plus 192 new samples; N = 1,024 is the N = 256 sums plus 768 new samples.
- Seeds: 11630000 + 100 i + k. Tracer seeding and the PCG32 precaution are unchanged.
- Pilot views: F3_W0, F0_V0, SEQ_A_lift_3_V0 and SEQ_B_slide_2_V0. All four are WL116 failures, chosen for difficulty.
- Budget rule: N* is the smallest level at which P1–P3 hold at every pilot view for both arms. If N = 1,024 does not qualify, the outcome is PRECISION_UNRESOLVED and the batch stops.

**Decision (unchanged from WL116).** If precision qualified, A2 would extend all 11 SELECTION geometries to N*. A3 would then apply the original WL116 Stage A rule:
- JOINT: J16_8 passes the full gate at ≥ 44 of 48 contact-valid views, and R7 at every tracked view.
- FORM: the same rule for CARA8.
- Outcomes: A PRECISION_UNRESOLVED, B JOINT_REPRESENTATION_NOT_ADEQUATE, C FORM_NOT_ADEQUATE, D JOINT_AND_FORM_ADEQUATE. Only D continues automatically into WL116 Stages B–H.

## 3. Execution record (facts, including the incidents)

**Machine.** Local RTX 5080 16 GB (driver 610.88), Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.7.1 (`external/8dna26/.venv-cu128`).
- vislab70 had only 44 GB free, too little for the later constructions. The WL116 joint constructions exist locally, bit-identical to the vislab70 evidence run.

**Chain.** `chain116a.sh`: one detached chain with stage markers and automatic gate transitions.

| Step | Finished | Wall time | Result |
|---|---|---|---|
| Extend pilots to 256 | 15:48 | 456–625 s per geometry | |
| Accumulation tests (256) | 15:48 | | pass |
| Pilot streams (256) | 17:37 | | |
| Precision (256) | 17:37 | | not qualified |
| Extend pilots to 1,024 | 20:02 | 1,838–2,516 s per geometry | |
| Accumulation tests (1,024) | 20:02 | | pass |
| Pilot streams (1,024) | 21:00 | | |
| Precision (1,024) | 21:00 | | not qualified → **STOP** |

- Total chain time: 5 h 48 min.
- GPU: mean utilisation 75 % (extension ≈ 56–59 %, streams 92–97 %); peak memory 15.9 of 16.3 GB.

**Accumulation tests** (`tests116a_accumulation_n{256,1024}.json`): X1 accumulation, X2 seed separation, X3 parity balance and X4 nesting pass for all 4 geometries at both levels.

**Incident 1: streams VRAM spill.**
- In the N = 256 streams, single readout passes took 1,528–1,707 s instead of about 25 s. Windows WDDM had moved about 2.1 GB of the process into shared system memory.
- Execution fix `a045d2b0` (no numerical effect): release Dr.Jit's malloc cache between readout passes. It took effect from the N = 1,024 streams.
- At N = 1,024, 6 of 8 passes took 22–105 s, but 2 still took 1,453 s and 1,629 s. The fix reduced the spill but did not remove it.
- Readout values are unaffected: same code path, same seeds.

**Incident 2: owner request to move off the personal PC.** The owner asked to move WL116A off the personal RTX 5080 once an idle lab GPU appeared.
- `2cac877c` (execution only): the continuation junctions fall back to POSIX symlinks on Linux.
- `d04c01b3`: `srv116a/stage69.sh` pre-staged the repository and the inputs on LabServer69 (109 GB).
- `584bc487`: `srv116a/watch_gpu.sh` polled LabServer69 every 10 minutes and launched nothing.
- LabServer69 was never idle: 17 GB used at 100 % by NeLT and two WL114C trainings. The chain therefore ran entirely on the RTX 5080, and nothing was moved.
- The first watcher instance also polled vislab70 and logged a false trigger. It was ignored: vislab70's space had been promised to NeLT.
- Staging's final check printed `FAILED verify`. This is a format artefact: Git Bash `sha256sum` writes a `*` binary marker, Linux writes two spaces. After normalisation all 66 conJ / capture hashes are identical.
- The staged copy `~/rest_sa116a` remains on LabServer69 (109 GB), awaiting an owner decision on deletion.

**Incident 3: vislab70 cleanup (owner decision, for the NeLT project).** `~/rest_sa116` on vislab70 was deleted except its 57 checkpoint files (289 MB).
- **Correction to the WL116 worklog's location statement.** WL116 says its constructions and captures remain on the server; they no longer do.
- The WL116 joint constructions (bit-identical) and captures now exist only locally, in `results/ecro_sa116/primary/stageA/{conJ,capture}`.
- The raw WL116 evidence stays in `results/ecro_sa116/vislab70/` (hashed in `evaluation/116/manifest.json`).

**Open machine question.** The owner's question of where WL116A should run was overtaken by the stop.

## 4. Stage A1 results (pilot views; frozen rules; `stageA1_pilot_precision_n{256,1024}*.json`)

Each value is the ratio to its frozen limit; ≤ 1 passes. The N = 64 row is J16_8 only: those are the WL116 streams, in which CARA8 has no half tables.

| View | N | J16_8 P1 / P2 / P3 | CARA8 P1 / P2 / P3 | Qualified (J16_8, CARA8) |
|---|---|---|---|---|
| F3_W0 | 64 | 3.92 / 4.19 / 0.45 | — | no, — |
| F3_W0 | 256 | 1.90 / 2.01 / 0.21 | 1.52 / 1.97 / 0.20 | no, no |
| F3_W0 | 1,024 | 0.84 / **1.04** / 0.51 | 0.59 / 0.98 / 0.51 | **no**, yes |
| F0_V0 | 64 | 3.37 / 3.34 / 0.16 | — | no, — |
| F0_V0 | 256 | 1.68 / 2.13 / 0.43 | 1.38 / 2.13 / 0.43 | no, no |
| F0_V0 | 1,024 | 0.77 / 0.90 / 0.16 | 0.65 / 0.88 / 0.16 | yes, yes |
| SEQ_A_lift_3_V0 | 64 | 2.32 / 3.04 / 0.28 | — | no, — |
| SEQ_A_lift_3_V0 | 256 | 1.19 / 1.26 / 0.14 | 0.93 / 1.21 / 0.14 | no, no |
| SEQ_A_lift_3_V0 | 1,024 | 0.72 / 0.78 / 0.10 | 0.62 / 0.77 / 0.10 | yes, yes |
| SEQ_B_slide_2_V0 | 64 | 3.24 / 3.48 / 0.46 | — | no, — |
| SEQ_B_slide_2_V0 | 256 | 1.68 / 1.79 / 0.14 | 1.26 / 1.77 / 0.15 | no, no |
| SEQ_B_slide_2_V0 | 1,024 | 0.75 / 0.89 / 0.26 | 0.44 / 0.88 / 0.26 | yes, yes |

- P1 and P2 fall close to 1/√N: from 256 to 1,024 the ratio is 0.44–0.61 for P1 and 0.48–0.64 for P2.
- P3 stays far below its limit at every level. Its 1-dof half-bias differences fluctuate (F3_W0: 0.21 → 0.51).

**Frozen decision.** PRECISION_QUALIFIED = false at N = 1,024, the ladder maximum, so the outcome is **A_PRECISION_UNRESOLVED** and the batch stops.
- N* is undefined. A2, A3 and Stages B–H were not run.
- The single failing check is J16_8 P2 at F3_W0 (0.519 %); CARA8 passes the same check at 0.492 %.

## 5. Post hoc diagnostic (after the frozen stop; descriptive; changes no verdict)

`posthocA116a.py` evaluated the original WL116 gate quantities at the four pilot views for every oracle arm at N = 64, 256 and 1,024 (`posthoc_pilot_views_original_gate_and_precision_by_N64_N256_N1024.json`).
- The N = 64 rows recomputed locally equal the stored WL116 metrics for every arm and view (R1L counts and pass flags).
- This is **not** the A3 decision. The pilot set is 4 of the 48 contact-valid SELECTION views, chosen as WL116 failures, and R7 is not re-evaluated.

**Full original static gate, J16_8 / CARA8:**

| View | N = 64 | N = 256 | N = 1,024 |
|---|---|---|---|
| F3_W0 | fail (R1L 59 / 56 windows, R5a RMSE) | J16_8 fail (R5a RMSE only); CARA8 pass | pass / pass |
| F0_V0 | fail (R1L 43 / 44, R5a RMSE) | pass / pass | pass / pass |
| SEQ_A_lift_3_V0 | fail (R1L 4 / 5, R5a RMSE) | pass / pass | pass / pass |
| SEQ_B_slide_2_V0 | fail (R1L 44 / 44, R5a RMSE) | pass / pass | pass / pass |

- **Biases do not move with N.** J16_8 near bias, N = 64 → 1,024: F3_W0 +0.52 → +0.51 %, F0_V0 +0.66 → +0.66 %, SEQ_A +0.55 → +0.54 %, SEQ_B +0.51 → +0.55 %. CARA8 is within 0.01 pp of J16_8.
- **The failing classes fall with N.** At these views, the classes that made J16_8 / CARA8 fail in WL116 (R1L and R5a RMSE) vanish as the per-slot sample count grows, while every bias class stays fixed. That is the behaviour of estimator noise, not of a systematic representation error.
- **A1's prediction was wrong.** A1's planning estimate of a systematic floor (about 35 failing R1L windows at F0_V0 at n = 1,024) was not borne out: the observed count is 0. A1 had flagged those per-window systematic estimates as unstable.

**Controls.**
- **J16_4 / CARA4 (4 × 4 sub-bins).** At SEQ_A_lift_3_V0, 13 R1L windows persist from N = 256 to N = 1,024 (18 / 17 at N = 64). At F0_V0, R4 fails at N = 256 and 1,024 (it passed at 64). This is a systematic residual at Ka = 4 that Ka = 8 does not show at these views.
- **CAR.** R4 fails at all four views at every N, and R1L at three. This is unchanged from WL116.
- **PC4.** Fails at every view (R1L, R4; at SEQ_A also R1 and R2). PC4 and CAR do not depend on N.

**Figures** (`evaluation/116A/`; one absolute residual scale for every residual map of this worklog, max 0.252 HDR luminance, sqrt colour map):
- `pilot_precision_P1_P2_P3_relative_to_frozen_limits_vs_samples_N64_N256_N1024_dots.png`
- `pilot_views_R1L_failing_windows_and_near_floor_bias_vs_samples_N64_N256_N1024_by_arm_lines.png`
- `pilot_views_original_gate_requirement_pass_fail_matrix_by_arm_and_samples_N.png`
- `pilot_<view>_reference_PC4_and_J16_8_at_N64_N256_N1024_with_absolute_residual_maps.png` (4 views). The lower-silhouette arc error of J16_8 visible at N = 64 fades by N = 1,024.

## 6. Final report

### Implementation Fact
- Everything is experiment-local in `experiments/ecro_sa116/`; no shared or production file was edited.
- Code: the WL116A protocol, `a1_116a.py`, `stageA116a.py` (nested extension and pilot streams), `tests116a.py`, `analyzeA116a.py` (precision / decide) and `chain116a.sh`.
- Execution fixes: `a045d2b0`, `2cac877c`. Migration helpers: `srv116a/stage69.sh`, `srv116a/watch_gpu.sh`.
- Post hoc / package: `posthocA116a.py`, `package116a.py`.

### Measurement
- Precision P1–P3 at the four pilot views for N = 64 / 256 / 1,024 (table in §4).
- At N = 1,024: 7 of 8 checks qualify; J16_8 P2 at F3_W0 is 1.04× its limit.
- Post hoc (pilots only): the full original static gate passes for J16_8 and CARA8 at 4 / 4 views at N = 1,024. Near bias stays at +0.51 to +0.66 % at all N.

### Observation
- The noise quantities scale as about 1/√N.
- Every bias quantity is flat in N.
- The Ka = 4 controls keep systematic failures that the Ka = 8 arms do not show at the pilot views.

### Interpretation (bounded: one SSS family, one light per configuration, four pilot views)
- At the four pilot views, WL116's J16_8 / CARA8 failures behave entirely as oracle estimator noise. Nothing in the pilots indicates a systematic Ka = 8 representation error above the gate tolerances.
- This does **not** establish joint or form adequacy:
  - the frozen precision qualification failed;
  - 44 of the 48 contact-valid SELECTION views were not evaluated at N > 64;
  - R7 was not re-evaluated.
- Under the frozen rules, the experiment is **unresolved**, not a representation-class failure.

### Unresolved Question
- Would J16_8 / CARA8 meet the original rule at ≥ 44 of 48 SELECTION views, with R7, once the oracle is precision-qualified?
- By 1/√N, P2 at F3_W0 would qualify somewhere between N = 1,024 and 4,096. Any level above 1,024 is outside the protocol (do-not list), so this is an owner decision.
- CARM compressibility, source transfer, learned reproduction, independent / dynamic / source-response validation, R3, R9 and cost: all NOT_RUN.

### Architecture Verdict

Answers to the brief's questions:
1. **Share of WL116's failure due to estimator noise.** Under the frozen rules: not determined. Post hoc at the four pilot views: all of it. Every failing class (R1L, R5a RMSE) disappears with N, and the biases are unchanged. The other 44 views are unmeasured.
2. **Required physical precision achieved?** No. 7 of 8 pilot checks at N = 1,024; J16_8 P2 at F3_W0 is 0.519 % against 0.5 %.
3. **J16_8 under the original joint rule.** Not decided (A3 not run). Post hoc: 4 / 4 pilot views pass at N = 1,024.
4. **CARA8 form.** Not decided. CARA8 precision-qualifies at all four pilot views. Post hoc: 4 / 4 pilot views pass at N = 1,024.
5. **Systematic error remaining after variance control.** At the pilots, a positive near bias of +0.5 to +0.7 % (within ±3 %) and no failing requirement. Ka = 4 controls keep systematic R1L at the lifted view and R4 at F0_V0. Not measured on the full set.
6. **CARM physically adequate?** NOT_RUN.
7. **Modulation valid across source inputs?** NOT_RUN.
8. **Coefficient and computation budget.** Compact budget NOT_RUN. Oracle construction cost measured: about 173 s per 64 new samples per slot per geometry. N = 1,024 needed 31–42 min of extension per pilot geometry and 9.8 GB per four-geometry level.
9. **Can learned ECRO reproduce it?** NOT_RUN.
10. **R1L, R4 and R5 failures resolved?** At the pilots, post hoc: yes for J16_8 / CARA8 at N = 1,024. R4 passes at every N; R1L and R5a resolve with N. Full set not established.
11. **R7 improvement preserved?** Not re-evaluated. WL116's R7 pass for every 16 × 16 arm stands.
12. **Source independence and dynamic reuse preserved?** NOT_RUN.
13. **Compact representation materially more efficient than explicit joint subdivision?** NOT_RUN.
14. **What still prevents the Mandatory SSS Gate from resolving.**
    - The precision of the explicit joint oracle is not qualified, so there is no joint / form decision.
    - Compact, learned, static, dynamic, generalisation (R9), equal-time (R3) and cost evidence are all missing.

| Classification | Result |
|---|---|
| Estimator precision | **PRECISION_UNRESOLVED** (frozen; 7 / 8 pilot checks at N = 1,024) |
| Joint physical information adequacy | Not decided. Post hoc pilot evidence is consistent with adequacy; WL116's historical label is unchanged |
| Deployable-form physical adequacy | Not decided (same as above) |
| Compact representation adequacy | NOT_RUN |
| Source-independent operator compatibility | NOT_RUN |
| Learned representation adequacy | NOT_RUN |
| Static correctness | NOT_RUN (learned) |
| Dynamic correctness | NOT_RUN |
| Generalisation | NOT_RUN |
| Runtime viability | NOT_RUN |

- **Mandatory SSS Gate: NOT_RESOLVED** (unchanged; R3 and R9 missing).
- Nothing is selected, qualified, promoted or adopted. No next batch is started.

**Completion question.** *Was WL116 stopped because the representation was physically inadequate, or because the oracle was insufficiently precise?*
- Under the frozen WL116A rules: unresolved.
- Descriptively, at the four hardest pilot views, the evidence points to insufficient oracle precision, not to physical inadequacy.

### Reproducibility
- **Commits.**
  - `ab314f85`: protocol and code, before evidence.
  - `a045d2b0`, `2cac877c`: execution fixes, no scientific change.
  - `d04c01b3`, `584bc487`: migration helpers.
  - This worklog commit: post hoc script, package script, figures, docs.
- **Seeds.** New samples use 11630000 + 100 i + k (piece k); chunk seed = seed × 16 + c; launch seed = chunk seed × 1000003 + launch. Readouts use the WL114 reference seeds.
- **Sample accounting.** Added counts and parity totals are recorded per geometry in the test JSONs. Nesting: N = 1,024 = 64 (WL116) + 192 + 768.
- **Environment.** RTX 5080, Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.7.1. Construction is bit-identical to the 3090 runs (WL116 cross-machine check).
- **Raw data.** `results/ecro_sa116a/primary/`:
  - `stageA/conJ_n256` and `conJ_n1024`: 9.8 GB each.
  - `streams_n256` and `streams_n1024`: 363 MB each.
  - Plus analysis, tests and logs, including `gpu_util.csv`.
  - Every raw file is sha256-hashed in `evaluation/116A/manifest.json`.
