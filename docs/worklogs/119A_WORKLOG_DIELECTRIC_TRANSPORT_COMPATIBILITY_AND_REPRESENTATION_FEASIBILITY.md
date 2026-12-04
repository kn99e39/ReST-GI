# Worklog — WL119A (D01): Dielectric Transport Compatibility and Representation Feasibility (2026-12-04)

**Batch class.** Suffix batch 119A of XDT, by owner decision (2026-12-04).
- The brief "ReST-GI — D01 Dielectric Transport Compatibility and Representation Feasibility" labelled itself D01, an independent architecture investigation.
- D01 Amendment 1 made the work a dependent follow-up of XDT: XDT's estimator coverage gap, R0 / R1 ownership, and XDT's deferred Stage C / D. The owner therefore classified it as a suffix batch.
- **Alias only:** XDT ≡ WL119. `docs/worklogs/XDT_WORKLOG_DIELECTRIC_TRANSMISSION_FEASIBILITY.md`, `experiments/ecro_diel_xdt/` and `evaluation/XDT/` keep their names and content.
- D01 stays the research identifier (experiment directory `experiments/ecro_d01`, protocol id `d01`).
- The predeclared conditional extensions (EXC, SPR; at most one used) are part of 119A, by owner decision.

**Question.** Can ECRO represent physically relevant dielectric transport in dynamic scenes, while preserving:
- reusable learned weights;
- source-independent operator state;
- source linearity and non-negativity;
- K / C ownership?

**Answer in one line.** **Not established on this workload.**
- **Physical side, smooth glass: holds.** The complete estimator is qualified, R1 counting is address-consistent, and on the SPR layout the receiver oracle is within parity.
- **Representation: not adequate.** The glass's own surface tables and the HIGH caustic are INADEQUATE on every tested layout, and the existing factorization does not fit the glass tables (ECRO layout still improving, SPR layout failing).
- **Learned and dynamic: not reached.** Stage D was not admitted, so learned and dynamic dielectric support are NOT_RUN.

**Locations.**
- **Branch.** `ecro_dielectric` (from `ecro_lr3_adapter` at `be08e0bd`), worktree `.claude/worktrees/d01`. `main` and WL118 are untouched.
- **Code.** `experiments/ecro_d01/`.
- **Protocol.** `experiments/ecro_d01/protocol/d01.json`, committed with the code before any primary evidence: commit `42ffdff9`.
- **Raw results.** LabServer69 `~/rest_d01/primary` (sha256 list in the package).
- **Reviewer package.** [`evaluation/119A/`](../../evaluation/119A/): `index.html`, `index.pdf`, `manifest.json`, figures and review copies of every decision file.

## 1. Preserved state and inputs

**Preserved and unchanged.**
- The adopted main-branch architecture.
- ECRO model86 and every checkpoint.
- WL118, and every historical worklog and verdict.
- XDT's protocol, results and verdicts.
- CARM and SSS architecture selection are not reopened.

**XDT reuse (Amendment 1: XDT is authoritative; requalify only what is changed, new or uncertain).** The XDT worklog blob `73dbc573…` was verified; the XDT freeze was `95574fe4`.
- **Reused without requalification:**
  - the smooth dielectric BSDF properties: Snell direction, Fresnel response, TIR, 1 / η² radiance weighting, index-matched pass-through. On LabServer69 the XDT tests were re-run as a check that the BSDF stack is the same. This is not a new qualification.
  - the R0 / R1 definitions and their total-radiance equivalence. They are re-measured as an identity, because the D01 tracer is new code.
  - native-BSDF Mitsuba path / ptracer as the independent references, and the validity of the area-light refractive caustic reference.
- **Requalified:**
  - the rough dielectric (GGX α 0.1, reference-only in XDT);
  - the complete estimator Q (new code);
  - the B emulation;
  - table noise, using two independent replicas and two camera seeds in every representation comparison.
- **Superseded and not used:**
  - XDT's interim angular-expressiveness attribution, which XDT withdrew;
  - XDT fixtures B / C as learned-HIGH workloads. Their NEE-reachable HIGH was 0.5–0.7 % of receiver radiance.

## 2. Design (fixed in the protocol before any primary evidence)

**Machine.** LabServer69 RTX 3090 24 GB (driver 550.54.15).
- Stack: Mitsuba 3.5.1 `cuda_ad_rgb`, Dr.Jit 0.4.6, torch 2.3.1.
- Placement: the owner's instruction 「넌 69번 쓰렴」 superseded the first instruction (local execution) before any evidence. The RTX 5080 ran development checks only.

**Workload.** Open-front room 3 × 2 × 3 m:
- floor grey 0.5;
- back wall grey 0.6;
- left wall red, right wall green;
- ceiling white 0.7;
- 25 cm patches, 576 room patches.

Sphere: radius 0.30 m, 8 × 4 equal-area patches.

Area light: radius 0.15 m, radiance 60.

Fixtures:
- S: smooth glass, IOR 1.5;
- R: rough glass, GGX α 0.1;
- O: opaque Lambert 0.5 control;
- M: index-matched null, IOR 1.0;
- N: no object;
- L: glass slab, used only in Stage A / B;
- S_moved and O_moved: rigid edits.

Cameras V0 / V1 at 256². ROIs come from primary-ray class maps:
- floor_caustic, floor_near, floor_far, walls, ceiling;
- receiver = floor + walls + ceiling;
- object.

The camera-visible emitter is excluded. The fixture design (ceiling, 0.15 m light) was fixed before any evidence, so that HIGH is material (Amendment 1 §6).

**Arms.**
- **P:** Mitsuba path (depth 64, no RR) and ptracer, native BSDFs, two independent halves each.
- **Q:** the D01 complete estimator: NEE + BSDF sampling with MIS; emitter hits after a delta vertex weighted 1, which is the only access to the light-side-delta family. Q is tagged by:
  - family (REACH / UNREACH);
  - events under R0 / R1 / R1x;
  - EMITVIS;
  - Bcov;
  - dielectric mediation;
  - the address class of the rule's event-2 vertex.
- **B:** the original ECRO estimator rules (pt86), emulated: NEE only, opaque shadow rays, paths end at back faces and at transmissions.
- **O:** physical oracle tables under R1, built from Q.
- **L:** the learned ECRO86-family operator, only if admitted.

**Counting.**
- R0: every interaction is one event (current ECRO).
- R1: a run of consecutive delta interactions on the dielectric object is one event (XDT; experiment-local).
- R1x: diagnostic only.

LOW = events 1–2, HIGH ≥ 3.

**Stages and automatic rules.** All rules are in `d01.json`; `chain_d01.sh` applies them without intervention.
- **A.** Reference, estimator and ownership qualification per fixture / view / ROI: the reference rule, the Q rule, the B-vs-Bcov rule, the accounting identity, address consistency, and the null interface (M vs N).
- **C0.** The workload gate on S receiver:
  - HIGH share ≥ 0.10;
  - dielectric-mediated HIGH share ≥ 0.01, with seed noise ≤ 0.10;
  - edit response S → S_moved ≥ 0.03, with SE ≤ ⅓ of it.

  Gate to C: Q and the references qualified on S_V0 and O_V0, and the workload qualified.
- **B.** Rough GGX BSDF tests (energy and passivity, sampling vs evaluation, generalized reciprocity, smooth limit), plus the XDT smooth stack check.
- **C1.** Physical oracle tables read on camera, using the debiased block metric with two table replicas and two camera seeds, and bootstrap SE.
  - Verdict per ROI: ADEQUATE / INADEQUATE / PRECISION_LIMITED (tol 0.05, SE ≤ 0.015).
  - Layout rule: coarse if S is within max(tol, O + 0.02); else SPR if the same holds on SPR; else none.
  - Uniform 4 × 4 refinement is attribution only.
- **C2.** The existing ECRO factorization, as free per-patch factors at fixed geometry:
  - 128 training and 32 held-out lights, 20,000 steps, two seeds;
  - local / global component diagnostics;
  - the source-encoding diagnostic;
  - EXC, the conditional extension, defined on the ECRO 8 × 4 sphere;
  - the SPR-layout fit only when C1 selected SPR;
  - an image check on held-out lights.
- **D.** Learned feasibility with the ECRO86 recipe:
  - 512 training geometries, 64 held-out geometries, 32 held-out-light configurations;
  - 24,000 steps, seeds 11901 / 11902;
  - criteria: geometry and source generalization, field quality, image quality, and a material-blind substitute control.
- **E.** A frozen-checkpoint dynamic sequence: 8 frames, the sphere moving, two lights. Criteria: change slope and correlation, the stale ratio, revisit, and contracts.

**Extensions (at most one used, predeclared).**
- **SPR:** sphere 32 × 16 equal-area patches. It is object-attached, geometry-only and source-independent, and is applied to the glass and to the opaque control alike. The ECRO operator form is unchanged.
- **EXC:** an analytic backward excursion operator of the isolated smooth sphere. It is geometry-only, source-independent, linear, ≥ 0 and translation-invariant.

**Verdicts.** `verdicts_d01.py` maps the stage decision files deterministically onto:
- Amendment 1's eight verdicts;
- the brief's eleven categories (protocol `verdict_mapping`).

## 3. Development runs and changes before the freeze

The development runs were devrun and devchain on LabServer69 at 1/16 sample budgets, with shortened fits and training and truncated Stage D splits. They are not evidence. Every rule change they caused was made before the freeze and is disclosed in the protocol:
- **Stage A (`stage_A.dev_rule_changes_before_freeze`).**
  - The light tracer has zero probability on the smooth-object ROI by construction, so Q vs path qualifies the reference there.
  - The null-interface rule now gates only the total. The R1 ownership shift of the index-matched sphere (about 1.2 points LOW → HIGH) is reported as a measurement.
- **Stage B (`stage_B.dev_rule_change_before_freeze`).** The maximum-deviation reciprocity criterion over 4,096 pairs failed with 0.57 %. The failing pairs sit at the critical angle, where float32 cancels 1 − F. The criterion was replaced by the 99th percentile and the f-weighted mean over 65,536 pairs.
- **Stage C1 (`stage_C1.spr_origin`).** A first candidate, DPR (stationary cells near the sphere), was replaced by SPR. The devchain split the S receiver error by the address class of the table read: about 0 for the stationary surfaces, 0.28 for the dielectric's outer surface. The SPR level is the 4 × 4 level of the attribution (not tuned). The devchain SPR values were seen at 1/16 budget.
- **Stage C2 (`stage_C2.dev_redesign_before_freeze`).**
  - The 24-light full-batch fit memorised its lights; it was replaced by 128 / 32 lights.
  - The second draft fitted only the C1-selected layout. Under that draft the existing-factorization verdict would have been taken on SPR, and EXC could not be evaluated. The existing factorization is therefore always fitted on the ECRO layout. Thresholds are unchanged.
- **Source term (`development_runs`).** The dev4 SPR / coarse sphere power ratio of 1.059 is source-point sampling noise of the frozen recipe (dev5). The recipe is unchanged.
- **Second devchain (`development_runs`).** The restructured C2 ran at 1/16 budget with 3,000-step fits. Its values were seen before the freeze; no threshold, rule or admission changed in response.

**Pre-freeze code review (`pre_freeze_code_review`).** An independent read-only review of the D01 code ran before the freeze. Its findings, and what changed:
1. **C1 job race.** The C1 tables and their camera readouts shared one concurrent job file, so a readout could start before its table existed. At full budget that would have stopped the chain; in the devchain it failed once and passed on retry. The readouts moved to their own job file, C1ro, which runs after the tables. Execution only.
2. **C2 image check.** It paired the seed-1 fitted table with the seed-2 table across the two camera seeds. That measures the cross-covariance of the two seeds' errors and drops each seed's own error. Each seed's table is now paired with itself across the camera seeds, and the maximum over seeds is used. The rule and thresholds are unchanged; at development budget the value moved 0.1529 → 0.1531.
3. **Development switches.** They could be inherited from the launching shell. The chain now unsets them, sets the tracer settings explicitly and logs every `D01_*` variable.
4. **Verdicts.** A state-size key was misnamed. INCONCLUSIVE for an unconverged fit now applies only to the full fit whose rule failed (O, or S when O passed), as the protocol states.
5. **Source-encoding diagnostic.** An unreachable SPR branch was replaced by an assertion; the diagnostic runs on the ECRO layout.
6. **Convergence test.** The last / previous 1,000-step loss test is weak at the end of a cosine schedule. A step-doubling control was added (`stage_C2.convergence`): seed 1 is refitted at half the steps; a held-out error ratio full / half below 0.90 on a rule region means the fit is still improving. It only separates NOT SUPPORTED from INCONCLUSIVE for a failing fit.

Added as descriptive reporting: the integrated ROI energy ratio of every pooled readout, so that caustic energy is reported next to the spatial error (brief section 5). Noted without change:
- The Stage D training-fit error uses the training replica as one factor. It is biased low by the memorised noise, which is negligible at about 0.7 M parameters vs about 240 M targets, and it makes the generalisation ratio slightly stricter.
- Every job skips an existing output, so the frozen run uses a fresh run root.

**Pre-freeze verification (devtest, LabServer69; not evidence).**
- The C1 / C1ro split ran on a fresh root at 1/16 budget with 0 job failures, including retries.
- The step-doubling controls ran at development steps (1,500 vs 3,000). Minimum ratios: O 0.845, Os 0.847, S 0.832, Ss 0.791 (still improving); S exc 0.946 (not). These values were seen before the freeze; the 0.90 threshold was set before they existed and was not changed.
- The fixed C2 / D / E analyses, the verdicts, the figures and the reviewer package ran end-to-end on the development root.

## 4. Stage A: physical estimator, references and ownership

Primary run, 2026-12-04 19:24 → 20:33 (LabServer69 clock). Measured on V0 for every fixture and on V1 for S and R. Decision file: `A/stageA_decisions.json`; values: `A/stageA_metrics.json`.

**References and the complete estimator Q (qualified on all 10 fixture-views).**
- **Reference.** Mitsuba path vs ptracer agree within 0.39 % on every ROI the light tracer can reach: the largest gap is the S_V0 floor_near; receiver ≤ 0.05 %.
  - Where the camera first sees a smooth dielectric (object ROI of S, M, L, S_moved, S_V1), the light tracer has zero probability by construction: its value there is −99 %.
  - On those ROIs the frozen rule qualifies the reference by Q vs path instead.
- **Q vs path.** Within 0.70 % on every ROI: receiver ≤ 0.02 %; largest −0.70 % on the S_V0 floor caustic, 221 pixels.
- **Accounting identity.** Holds to ≤ 2.8 × 10⁻⁶ (relative) on every fixture-view. The R0, R1 and R1x totals are equal.
- **B emulation.** B equals its Bcov tag on every ROI: within 0.50 % in total and 0.91 % per event, largest on the floor-caustic and object ROIs. On the S receiver the gap is 0.01 %.

**Share of the complete radiance carried by the original estimator B (V0).**

| fixture | receiver | floor_caustic | object |
|---|---|---|---|
| S smooth glass | 0.964 | 0.055 | 0.084 |
| R rough glass | 0.967 | 0.062 | 0.110 |
| M index-matched | 0.960 | 0.192 | 0.009 |
| L slab | 0.949 | — | 0.382 |
| S_moved | 0.971 | 0.102 | 0.087 |
| O opaque | 1.000 | 0.998 | 1.000 |
| N no object | 1.000 | 0.999 | 1.000 |

What B misses:
- **S receiver.** 1.5 % light-side-delta UNREACH, 2.1 % REACH paths outside B's rules, < 0.01 % EMITVIS.
- **S floor caustic.** 74.5 % UNREACH (the direct refractive caustic) and 20.0 % REACH.
- **R floor caustic.** 93.8 % REACH. B ends a path at a transmission, so it misses rough transmission although every vertex is non-delta.
- **S object ROI.** 87.2 % REACH, 3.6 % EMITVIS.

B is complete on every opaque fixture.

**LOW / HIGH split (share of P, R0 → R1).**

| S_V0 | R0 LOW / HIGH | R1 LOW / HIGH |
|---|---|---|
| receiver | 0.775 / 0.225 | 0.785 / 0.215 |
| floor_caustic | 0.024 / 0.976 | 0.768 / 0.233 |
| object | 0.047 / 0.918 | 0.428 / 0.536 |

- **Rough glass.** R1 = R0, because the rough interactions are not delta. On the floor caustic LOW / HIGH is 0.027 / 0.973.
- **Dielectric-mediated R1 radiance, S receiver.** 1.1 % at event 2, 2.65 % in HIGH. On the floor caustic it is 74.4 % at event 2 (the LOW refractive caustic) and 20.3 % in HIGH.

**Address consistency (class 3 = dielectric back face; share of HIGH; rule ≤ 0.001).**
- **R0.** Inconsistent on every dielectric fixture. Object ROI: S 0.949, M 0.998, L 0.780, S_moved 0.948, S_V1 0.936. Receivers 0.0006–0.0016.
- **R1.** 0 on every smooth fixture and ROI.
- **R1 on rough glass.** Object ROI 0.955 (V0) and 0.944 (V1); receiver 0.0008 / 0.0009 → inconsistent.
- **R1x (diagnostic).** 0 everywhere.

**Null interface (M − N).**
- The total is invariant within 0.06 % on every ROI.
- Under R1 the invisible interface still counts as one event. LOW → HIGH shift:

  | ROI | shift (points) |
  |---|---|
  | object | 33.4 |
  | floor_caustic | 29.0 |
  | floor_near | 11.9 |
  | floor_far | 1.4 |
  | receiver | 1.2 |
  | walls, ceiling | 0.3 |

  Reported as a measurement, as frozen.

**C0 workload (S receiver, R1): qualified.**
- HIGH share 0.215 (≥ 0.10).
- Dielectric-mediated HIGH 0.0265 (≥ 0.01; seed noise 0.0006).
- Edit response S → S_moved 0.251 ± 0.041 (≥ 0.03, SE ≤ ⅓). For comparison, O → O_moved is 0.045 ± 0.004.

**Deployable LOW (descriptive; Q LOW at 1 / 4 / 16 spp, 16 replicas).** Relative std of the ROI mean, and in brackets the median over 8 × 8 blocks (the value in the verdict file):

| ROI | 1 spp | 4 spp | 16 spp |
|---|---|---|---|
| S receiver | 0.59 % [14 %] | 0.26 % [7.4 %] | 0.10 % [3.7 %] |
| S floor caustic | 34 % [113 %] | 19 % [51 %] | 8.7 % [20 %] |
| O floor caustic | 8.4 % [24 %] | 4.6 % [12 %] | 2.3 % [5.6 %] |

The S caustic noise comes from the light-side-delta part, which only BSDF-sampled emitter hits reach.

## 5. Stage B: rough-dielectric BSDF and the smooth stack check

Rough GGX dielectric (α 0.1, IOR 1.5; `B/tests_rough_bsdf.json`): every test passes.

| test | result |
|---|---|
| passivity | importance-mode albedo ≤ 1: from outside 0.999 at θ 0.1 down to 0.911 at θ 1.5; from inside 0.989 → 0.850 |
| radiance scaling | transmitted radiance / importance = 0.4444 from outside and 2.2500 from inside: exactly 1 / η² and η² |
| sampling vs evaluation | sampled mean = integrated evaluation within SE at every tested angle |
| reciprocity, transmission (65,536 pairs; 14,358 transmission) | relative deviation q99 0.06 %; f-weighted mean 0.0 % |
| reciprocity, reflection | exact: max 4.7 × 10⁻⁶ |
| smooth limit (α 10⁻³) | R 0.0401 / 0.0459 / 0.1561 vs Fresnel 0.0400 / 0.0458 / 0.1561 |

The largest single reciprocity deviation is 5.4 %, at a pair whose f is 0.0003 × the median. This is the critical-angle cancellation behind the pre-freeze criterion change.

The XDT smooth BSDF stack re-check (`B/xdt_smooth_tests`) passes:
- Snell direction to 1.6 × 10⁻⁶ rad;
- the 1 / η² transmission weight to 3 × 10⁻⁸;
- mirror reflection;
- Fresnel pdf vs closed form to 10⁻⁷;
- TIR at the critical angle (0.7297 rad);
- exact IOR-1 pass-through.

## 6. Stage C1: physical oracle tables (output representation)

Physical oracle HIGH tables (R1), read on camera V0 (`C/stageC1.json`). Values are the debiased block error ε ± bootstrap SE, with the integrated energy ratio where relevant. The verdict per ROI follows the frozen rule: tol 0.05, SE ≤ 0.015.

**Receiver ROI (the layout decision).**

| layout | S ε | S verdict | O ε | S within parity |
|---|---|---|---|---|
| coarse (ECRO 8 × 4 sphere) | 0.070 ± 0.024 | PRECISION_LIMITED | 0.0075 | no (limit 0.05) |
| uniform 4 × 4 (attribution only) | 0.023 ± 0.008 | ADEQUATE | 0.0019 | yes |
| SPR (sphere 32 × 16) | 0.027 ± 0.009 | ADEQUATE | 0.0067 | yes |

**Decision.** layout = SPR, extension used = SPR, C1 admits Stage D.
- The coarse S miss is 0.020 above the limit, which is less than 2 SE (0.047).
- The coarse layout is therefore outside parity by the rule, but not resolved beyond the noise.

**Where the S error sits.** The table reads are split by the address of the event-2 vertex:
- **Class 0, stationary-surface tables:** 92.4 % of the receiver HIGH. ε 0.006 coarse, 0.000 uniform 4 × 4, 0.007 SPR.
- **Class 1, the dielectric's outer-surface tables:** 7.6 % of the receiver HIGH. ε 0.280 coarse, 0.093 uniform 4 × 4, 0.102 SPR.

The glass-surface table verdict is **INADEQUATE on every layout**.

**Other ROIs (S, SPR layout).**

| ROI | ε | verdict | coarse |
|---|---|---|---|
| floor_caustic (221 px, 6 blocks) | 0.172 ± 0.045, energy ratio 0.933 | INADEQUATE | 0.370, energy ratio 0.827 |
| floor_near | 0.018 | ADEQUATE | 0.091 INADEQUATE |
| floor_far | 0.002 | ADEQUATE | |
| walls | 0.008 | ADEQUATE | |
| ceiling | 0.007 | ADEQUATE | |
| object | 0.017 | ADEQUATE | |

- On the floor caustic, 86 % of the HIGH is read from the class-1 (glass-surface) tables, at ε 0.19.
- O is ADEQUATE on every ROI and layout; the largest is 0.020, the coarse floor caustic.

**Rigid edit (S_moved, coarse layout).** The S tables read on the moved geometry (stale) are compared with rebuilt S_moved tables.

| ROI | stale ε | rebuilt ε | stale / rebuilt |
|---|---|---|---|
| receiver | 0.109 | 0.059 | 1.85 |
| floor_near | | | 2.28 |
| floor_far | | | 2.22 |
| object | | | 4.60 |
| floor_caustic | | | 1.27 |

The receiver ratio is below the frozen 2.0, so the stale state is not distinguishable on the receiver by the rule. This is recorded, not gated.

## 7. Stage C2: existing factorization, source encoding, extension

The existing ECRO factorization was fitted to the physical oracle tables as free per-patch factors at fixed geometry, with no generator (`C2F/stageC2.json`).

| step | time (LabServer69) |
|---|---|
| table data | 20:39 → 22:12 |
| fits | 22:12 → 23:24 |
| EXC fits | 23:24 → 23:35 |
| camera readouts | 23:35 → 23:40 |

**Held-out lights (32), debiased relative field error.** Each value is the maximum over fit seeds 1 and 2; the local / global diagnostics use seed 1 only. Training-light error is in brackets.

| fit | all | room | glass | floor_caustic |
|---|---|---|---|---|
| O full (ECRO layout) | 0.027 [0.001] | 0.027 [0.001] | — | 0.012 |
| O local only | 0.035 | 0.034 | — | 0.013 |
| O global only | 0.083 | 0.083 | — | 0.047 |
| S full (ECRO layout) | 0.114 [0.084] | 0.097 [0.070] | 0.161 [0.119] | 0.278 |
| S local only | 0.144 | 0.124 | 0.195 | 0.366 |
| S global only | 0.127 | 0.115 | 0.160 | 0.228 |
| S exc (ECRO layout + EXC) | 0.099 [0.076] | 0.079 [0.057] | 0.150 [0.121] | 0.212 |
| Os full (SPR layout) | 0.031 [0.004] | 0.031 [0.004] | — | 0.016 |
| Ss full (SPR layout) | 0.225 [0.150] | 0.134 [0.065] | 0.237 [0.160] | 0.261 |

**Fit rules.** For all and room the limit is max(0.05, O + 0.02) = 0.05, because O + 0.02 = 0.047. For glass the limit is 0.10.
- **S, ECRO layout:** fails, 0.114 all and 0.161 glass. With O passing, the glass failure triggered EXC.
- **EXC (analytic backward excursion operator of the isolated smooth sphere; 16.8 MB):**
  - It is better than S full in room (0.079 vs 0.097) and glass (0.150 vs 0.161).
  - It is still above both limits, so it is **not admitted**.
- **Ss, SPR layout:** fails, 0.225 all and 0.237 glass.
- **O and Os:** pass, 0.027 and 0.031.

**Step-doubling control** (seed 1 at 10,000 vs 20,000 steps; held-out error, half → full):

| fit | all | room | glass | minimum ratio | still improving (< 0.90) |
|---|---|---|---|---|---|
| O full | 0.029 → 0.027 | 0.029 → 0.027 | — | 0.948 | no |
| Os full | 0.031 → 0.031 | 0.032 → 0.031 | — | 0.975 | no |
| S full | 0.160 → 0.110 | 0.145 → 0.089 | 0.204 → 0.161 | 0.614 | **yes** |
| S exc | 0.139 → 0.099 | 0.112 → 0.078 | 0.205 → 0.149 | 0.695 | **yes** |
| Ss full | 0.242 → 0.225 | 0.128 → 0.133 | 0.256 → 0.237 | 0.925 | no |

- Both ECRO-layout S fits, full and exc, are still improving at the frozen budget.
- The SPR-layout S fit is not still improving by the rule:
  - its room error rose with more steps (ratio 1.04);
  - its training-light error (0.150 all) is itself three times the tolerance.
- The last / previous 1,000-step loss ratio is 0.992–1.000 for every 20,000-step fit. This is the weak test that the step-doubling control was added for.

**Source encoding: NOT SUPPORTED.** The existing source term s is NEE irradiance per incident bin and patch. It is propagated through the excursion operator, EXC(s), and compared with the probed first-event outgoing radiance of the glass, F1, per light (160 lights, two replicas; medians below).

| measure | value | rule |
|---|---|---|
| bin-level debiased error | 0.523 (per light 0.41–0.73) | ≤ 0.10 |
| patch level (bins summed) | 0.206 (0.13–0.28) | ≤ 0.05 |
| flux ratio EXC(s) / F1 | 1.075 (1.00–1.18) | within ±0.05 |

The replica noise of the comparison (relative L1) is 0.060, against a measured 0.631.

**Camera check on held-out lights 128–131** (receiver ROI; rule: fit ≤ max(0.05, oracle of the same layout + 0.02); ± SE):

| layout / variant | S oracle | S fit | S passes | O oracle | O fit | O passes |
|---|---|---|---|---|---|---|
| ECRO, full | 0.098 ± 0.017 | 0.107 ± 0.018 | yes (limit 0.118) | 0.006 | 0.007 | yes |
| ECRO, exc | 0.098 ± 0.017 | 0.100 ± 0.017 | yes | — | — | — |
| SPR, full | 0.035 ± 0.008 | 0.060 ± 0.010 | **no** (limit 0.055) | 0.005 | 0.011 | yes |

- On the ECRO layout the fitted factors pass because the coarse oracle tables are themselves at 0.098 on these lights.
- **Floor caustic (camera, same lights):**

  | layout | oracle | energy ratio | fitted | energy ratio |
  |---|---|---|---|---|
  | ECRO | 0.394 | 0.661 | 0.420 | 0.628 |
  | SPR | 0.142 | 0.897 | 0.217 | 0.824 |

**Final C2 decisions.**

| decision | value |
|---|---|
| O full ok | yes |
| S full ok | no |
| EXC triggered | yes |
| EXC admitted | no |
| Os ok | yes |
| Ss ok | no |
| two extensions needed | no |
| source encoding | NOT SUPPORTED |
| C2 admits Stage D | no |
| C2 boundary | "factorization on the SPR layout" |

The chain then applied the admission rule. C1 selected SPR, so it needed Os and Ss to pass; Ss failed. At 23:40:44 the chain wrote `Stage D admitted: 0`, `STOP_D: not admitted by the frozen C1 / C2 rules`, computed the verdicts and set `ALLDONE`.

## 8. Stage D: learned feasibility

**NOT_RUN.** The frozen admission rule was not met (§7): C1 selected SPR, and the existing factorization does not fit the SPR-layout glass oracle tables.
- No Stage D data were generated and no learned operator was trained.
- No learned dielectric result exists for this workload.
- The verdict file reports the admission context:
  - C1 layout SPR;
  - C2 boundary "factorization on the SPR layout";
  - S full and S exc (ECRO layout) still improving under the step-doubling control.

## 9. Stage E: frozen-checkpoint dynamic sequence

**NOT_RUN.** No Stage D seed exists. The only dynamic evidence is at the physical level:
- the C0 edit response of 0.251 on the receiver (§4);
- the oracle stale / rebuilt ratios of the C1 rigid edit (§6).

## 10. Practical cost

| item | value |
|---|---|
| primary chain | 4.27 h wall on one RTX 3090 (19:24:25 → 23:40:44), i.e. 4.27 GPU-hours |
| GPU utilisation | mean 97.4 % (30 s samples) |
| peak GPU memory | 13.0 GB (C1 table builds, 4 processes); 3.7–7.6 GB in the other stages |
| figures and hashes | 14 s on 8 CPU cores, no GPU |
| raw run root | 4.0 GB, 529 files |

**Time and memory per stage.**

| stage | wall | mean utilisation | peak memory |
|---|---|---|---|
| A | 69.0 min | 99 % | 7.2 GB |
| B tests | 11 s | | |
| C1 tables | 2.5 min | 96 % | 13.0 GB |
| C1 readouts | 2.7 min | 95 % | 4.3 GB |
| C2 table data | 93.2 min | 95 % | 5.8 GB |
| C2 fits | 72.4 min | 100 % | 7.6 GB |
| C2 EXC fits | 10.4 min | 100 % | 3.7 GB |
| C2 readouts | 5.7 min | 87 % | 4.3 GB |

**Development and probes (LabServer69, 2026-12-04, not evidence).**
- dev, explore, devrun: 17:14 → 17:56;
- dev2: until 18:26;
- devchain: 18:02 → 18:59;
- devtest with the probe: 18:59 → 19:14.

In addition, the local RTX 5080 ran short development checks only.

**Extra state of the candidates (descriptive).**
- SPR has 1,088 patches instead of 608: 1.79× the per-patch state and table rows of the coarse layout.
- The EXC operator file is 16.8 MB.
- D01 sets no runtime target (`runtime_viability`: NOT EVALUABLE). No learned runtime exists, because Stage D did not run.

## 11. Execution record

**Run.** One detached chain from the frozen commit `42ffdff9`, deployed with `git -c core.autocrlf=false -c core.eol=lf archive`. All 35 deployed files were hash-verified against the commit blobs.
- The chain logged `D01_LOOP_RECORD=1 D01_VARIANT=cuda_ad_rgb` and no other `D01_*` variable.
- No job failed and no job was retried.
- Markers: `STOP_D`, `ALLDONE`.
- Times are LabServer69's clock, which runs a few minutes behind the local PC.

**Deviations from the protocol.** None. No rule, threshold, budget, seed, workload or code changed after the freeze.

**Execution notes (no effect on the evidence).**
- **Idle gap before the launch.** The pre-freeze probe finished at 19:14, but a local waiter missed its marker (an `ls A B` test that fails while one file is absent). The GPU therefore sat idle for about 10 minutes before the freeze and the launch at 19:24.
- **Orphaned development GPU logger.** The logger of the stopped devchain (`nvidia-smi … -l 30`, writing `devchain/gpu.csv`) was left running from 18:02. It was found and stopped by PID at 23:43, after the primary had finished. It issued one query every 30 s and did not touch the primary run root.
- **Post-processing.** Figures and the raw sha256 list were produced by one detached script from the frozen code after `ALLDONE` (`fig_d01.py`; 16 figures, 0 skipped).
- **Post-run presentation fix (package only).** The reviewer package's C1 table labelled a bracketed number "integrated ROI energy ratio", but printed the luminance-weighted ratio 1 + signed bias. One line of `package_d01.py` now prints the pooled RGB-sum `energy_ratio`, which is the descriptive measure the protocol names (`pre_freeze_code_review`) and the one quoted in this worklog. Both are descriptive and neither is a verdict input. For the S floor caustic the luminance values were 0.797 / 0.918 / 0.924 (coarse / SPR / uniform 4 × 4).

## 12. Answers to the brief's twelve questions

Scope of every answer: one workload family (a sphere in an open-front room; smooth and rough glass; one rigid edit; V0 / V1), primary run only.

1. **Dielectric families the original implementation already supported.**
   - B (pt86 rules) carries all of the opaque fixtures' radiance (B / P = 1.000).
   - On the dielectric fixtures it carries only REACH transport whose vertices are all front-facing and that never transmits. The glass acts as an occluder, and as a front-side mirror followed by NEE.

   | B / P (V0) | receiver | floor caustic | camera-seen glass |
   |---|---|---|---|
   | smooth glass | 0.964 | 0.055 | 0.084 |
   | rough glass | 0.967 | 0.062 | 0.110 |

   B produces no transmitted transport, no light-side-delta transport (caustics, light through smooth glass) and no camera-through-glass transport.
2. **Failures caused by missing or incorrect estimator coverage.** Every B deficit in §4 is a coverage failure:
   - paths end at transmissions;
   - there are no emitter hits after delta vertices;
   - rough transmission is excluded.

   The complete estimator Q closes them: it matches Mitsuba within 0.7 % on every fixture, view and ROI. No representation result here is affected by coverage, because every Stage C target is built with Q.
3. **Can the intrinsic response / geometric coupling separation accommodate dielectric interfaces?**
   - **Address and event level:** for smooth glass under R1, yes.
     - Every HIGH contribution is addressed at a non-dielectric surface, or at the glass's outer surface from outside.
     - There are no back-face addresses, and the totals are unchanged.
     - Not under R0, and not for rough transmission under R1.
   - **Representation level:** only for the stationary-surface tables (class 0, ε ≤ 0.007).
     - The glass's own outer-surface response is INADEQUATE on every layout (ε ≥ 0.093).
     - The existing factorization does not fit the glass tables in either its full form or its local / global components.
4. **Does the existing LOW / HIGH ownership contract remain physically valid?**
   - **R0, the current contract:** not for dielectrics. On every dielectric fixture, 78–99.8 % of the camera-seen-glass HIGH falls on back faces, which the front-hemisphere interface cannot address.
   - **R1 (experiment-local):** valid for smooth glass, being address-consistent with the identity exact.
     - It is not valid for rough transmission, where the class-3 share is 0.955.
     - It moves radiance of an invisible interface from LOW to HIGH: 1.2 points on the receiver, 33 points on the object ROI.
     - R1 is not adopted; adopting it would change the LOW / HIGH contract.
5. **Is the current HIGH representation sufficient?** No, on this workload.

   | element | result |
   |---|---|
   | coarse ECRO layout, receiver | 0.070 ± 0.024 vs the 0.05 limit (precision-limited; the miss is under 2 SE) |
   | glass outer-surface tables | INADEQUATE on every layout |
   | HIGH floor caustic | INADEQUATE on every layout |
   | existing factorization | does not fit the glass tables |

   For the opaque control every element is adequate.
6. **Which information is missing?** Measured, not fully attributed:
   - **Spatial resolution on the dielectric object.** Refining the sphere (SPR) brings the receiver from 0.070 to 0.027 and the glass-surface reads from 0.28 to 0.10.
   - **A residual in the glass-surface tables that 4 × 4 refinement does not remove** (0.093–0.102, SPR or uniform). Whether it comes from the 64-bin angular resolution or from the probe semantics is not isolated.
   - **The HIGH caustic.** 86 % of it is read from glass-surface tables; on SPR it is 7 % short in energy.
   - **In the factorization:**
     - The incident-bin NEE source term does not determine the glass's first-event response: bin level 0.52, patch level 0.21, flux +7.5 %, about ten times the replica noise.
     - The glass fits stay above the tolerance even on their training lights: 0.084 on the ECRO layout, 0.150 on SPR.
7. **Minimum validated representation or interface extension.**
   - **Physical oracle level:** the complete estimator Q, plus R1 counting (smooth only), plus the SPR layout. Together they are validated for the receiver HIGH (C1 parity).
   - **Glass-surface tables and caustic:** no tested extension is adequate.
   - **Existing factorization:** no validated extension exists.
     - SPR does not make it fit (Ss fails, converged by the rule).
     - EXC is not admitted: 0.099 / 0.150 against 0.05 / 0.10, and still improving.
8. **Can a learned candidate reproduce transmitted indirect illumination and relevant caustics?** **NOT_RUN** (Stage D not admitted).
   - **Oracle level, transmitted indirect light:** representable on SPR (receiver 0.027, floor_near 0.018).
   - **Oracle level, HIGH caustic:** not representable (0.17).
   - **Direct refractive caustic:** 74 % of the floor caustic under R1 is LOW, produced by the physical estimator. It is never counted as learned HIGH.
9. **Can a frozen checkpoint respond to actual dielectric geometry edits?** **NOT_RUN.** At the physical level:
   - the rigid edit changes the receiver HIGH by 0.251 ± 0.041;
   - stale vs rebuilt oracle tables differ by 1.85× on the receiver (below the 2.0 rule) and 2.2–4.6× on floor_near, floor_far and the object.
10. **Does dielectric support preserve existing opaque behaviour?**
    - **Learned:** NOT_RUN.
    - **Estimator:** Q equals B on the opaque fixtures.
    - **Oracle tables:** the opaque tables are ADEQUATE on every layout and ROI.
    - **Factorization:** it fits the opaque control on both layouts (field 0.027 / 0.031; camera check 0.007 / 0.011).
11. **Which conclusions are limited by estimator precision, learning or resources?**
    - **Precision:**
      - The coarse-layout receiver decision is PRECISION_LIMITED (SE 0.024 > 0.015).
      - The floor-caustic ROI has 6–7 blocks (SE 0.045–0.087).
    - **Optimisation budget:** both ECRO-layout glass fits were still improving at 20,000 steps, hence INCONCLUSIVE. Whether more steps would reach 0.05 / 0.10 is not measured.
    - **Learning:** none, because Stage D did not run. No learned conclusion exists.
    - **Resources:** none (4.3 GPU-hours).
    - **Workload breadth:** one fixture family, one sphere layout rule (SPR is sphere-specific) and one rigid edit.
12. **What must change before safe main-branch integration is possible?** Each of the following would have to exist first; none is planned or authorised here:
    - the complete estimator in the main target pipeline (§14.1);
    - an owner decision on event counting (R1 for smooth glass; no consistent rule for rough transmission; the null-interface shift);
    - an oracle-adequate representation of the glass's own surface response and of the HIGH caustic;
    - a factorization and source encoding that fit dielectric oracle tables;
    - learned (Stage D) and dynamic (Stage E) evidence;
    - reconciliation of the code dependencies in §14.

## 13. Scoped verdicts

Computed by `verdicts_d01.py` (frozen) from the stage decision files. Review copy: `evaluation/119A/final_scoped_verdicts_amendment1_and_brief_categories.json`.

**Amendment 1.**

| category | verdict | scope / basis |
|---|---|---|
| Complete physical dielectric target construction | **SUPPORTED** | Q vs the qualified reference on 54 smooth and 13 rough fixture-view-ROI cases, identity exact, null total invariant |
| Physical LOW compatibility | **SUPPORTED** | offline LOW is a bucket of the qualified estimator; B vs its Bcov tag holds everywhere; deployable LOW noise descriptive only |
| Interface and event ownership | **SUPPORTED** | smooth dielectric under R1 only; rough R1 not address-consistent (R1x is); R0 not consistent; null shift reported |
| Existing HIGH output representation | **CONDITIONAL** | with SPR; the coarse ECRO layout is not within parity (not beyond the limit by 2 SE); glass-surface tables INADEQUATE on every layout |
| Existing operator factorization and source encoding | **INCONCLUSIVE** | ECRO-layout glass fits (full, EXC) fail and are still improving at the frozen budget; source encoding NOT SUPPORTED; the SPR-layout fit fails (converged by the rule) |
| Learned dielectric HIGH feasibility | **NOT_RUN** | Stage D not admitted (C2 boundary: factorization on the SPR layout) |
| Dynamic frozen-weight reuse | **NOT_RUN** | no Stage D seed |
| Runtime viability | **NOT EVALUABLE** | D01 sets no runtime target; no learned runtime exists |

**Brief categories.**

| category | verdict | note |
|---|---|---|
| Physical estimator coverage | **SUPPORTED** | for the complete estimator Q. B misses 3.6 % of the receiver, 94.5 % of the floor caustic and 91.6 % of the camera-seen glass |
| Camera-side dielectric correctness | **SUPPORTED** | object ROI: Q vs path ≤ 0.14 % |
| Dielectric interface semantics | **SUPPORTED** | XDT smooth stack re-check, rough BSDF tests, null total invariant |
| LOW / HIGH ownership compatibility | **SUPPORTED** | smooth glass under R1, as above |
| Physical representation adequacy | **CONDITIONAL** | with SPR, as above |
| Transmitted indirect illumination | **NOT_RUN** | learned; oracle level: receiver 0.027 and floor_near 0.018 on SPR, ADEQUATE |
| Caustic representation | **NOT SUPPORTED** | HIGH caustic INADEQUATE on SPR (0.17, energy 0.93). The direct refractive caustic is physical LOW (Q qualified), never learned HIGH |
| Learned feasibility | **NOT_RUN** | |
| Dynamic geometry reuse | **NOT_RUN** | |
| Opaque fidelity retention | **NOT_RUN** | learned; physically, the opaque estimator, tables and fits are all within their rules |
| Practical runtime viability | **NOT EVALUABLE** | |

The material improvements measured here all come from physical estimation (Q, LOW) and oracle tables. None comes from a learned operator. Following Amendment 1, no learned dielectric support is claimed. Table noise and precision limits are not classified as architecture failures.

## 14. Integration dependencies (recorded, nothing integrated)

Nothing from this batch is integrated, merged or adopted. The points below are the exact places where D01 departs from, or re-implements, main-branch ECRO code. Each would need reconciling with future main-branch work.

1. **Physical target estimator.**
   - Main ECRO builds its physical LOW and its HIGH tables with the pt86 rules:
     - NEE only, with opaque shadow rays;
     - every vertex front-facing;
     - paths end at back faces and at transmissions.
   - Dielectric transport needs the complete estimator Q: NEE at non-delta vertices plus BSDF sampling with MIS, with emitter hits after a delta vertex at weight 1, depth 64, no RR.
   - `experiments/ecro_d01/tracer_d01.py` implements Q, but it is experiment-local. Its scene and layout API is D01's, not pt86's or `build_table`'s, and it is not a drop-in replacement.
2. **Event counting (LOW / HIGH contract).**
   - Main ECRO counts every interaction as an event (R0). R0 puts most dielectric HIGH on back-face addresses (§4).
   - R1 (a delta run on the dielectric is one event) is experiment-local. Adopting it changes the meaning of LOW / HIGH for dielectric paths and is an owner decision.
   - R1 alone does not cover rough transmission. An index-matched (invisible) interface moves radiance from LOW to HIGH under R1.
3. **Material vocabulary.** `model_d01.py` uses a D01-local material row (`common_d01.mat_row`). It has the same 69-dimensional width as the ECRO86 rows, but D01-local slot meanings:
   - Lambert albedo and a Lambert flag;
   - smooth and rough dielectric flags;
   - relative IOR − 1;
   - GGX α.

   The model86 vocabulary of the main line is not extended.
4. **State-ray weights.** D01 seeds the state rays per patch, so it carries per-patch state-ray cosines. model86 shares one pattern. This changes the generator inputs, not the operator form.
5. **Object layout.** SPR (32 × 16 equal-area sphere patches; N = 1,088 vs 608) is object-attached and geometry-only. It is defined for the D01 sphere only, with no general mesh rule. The main-line patch generator and table sizes are unchanged.
6. **Dielectric table probes.** The D01 tables probe dielectric patches on the outer side only, with a uniform point in the cell and a uniform direction in the bin (`tracer_d01.py`). They are read at the R1 event-2 vertex. Main `build_table` has no dielectric cells.
7. **Toolchain.**
   - D01 runs on Mitsuba 3.5.1 `cuda_ad_rgb`, Dr.Jit 0.4.6, torch 2.3.1 (LabServer69).
   - The LR3 adapter line was ported to Mitsuba 3.6.4 (WL114A). Integrating the tracer would need that port.
   - On the local RTX 5080 (3.5.1), recorded loops corrupt the cuda film accumulation of `mi.render`; the tracer header records it, and `D01_LOOP_RECORD=0` is required there.
8. **Branch base.** `ecro_dielectric` branched from `ecro_lr3_adapter` at `be08e0bd`. The WL117 runtime (`experiments/ecro_rt117`: frozen Dr.Jit programs, GPU-resident relation state) and WL118 are not touched. Any dielectric path would also need the runtime's frozen programs and relation state to carry the new estimator, counting and layout.

## 15. Unresolved questions

These are questions only. None is a plan or an authorised next step.

1. **Converged ECRO-layout fits.** Both ECRO-layout glass fits (full 0.114, EXC 0.099) were still improving at 20,000 steps. Would they meet 0.05 all / 0.10 glass at convergence?
2. **Residual in the glass-surface tables.** After 4 × 4 refinement (SPR 0.102, uniform 0.093) the residual remains. What causes it:
   - the angular resolution of the 64 bins;
   - the probe semantics (outer side only, uniform direction per bin);
   - or the R1 read at the event-2 vertex?
3. **HIGH caustic.** On SPR its error is 0.17 with energy ratio 0.93. Which information would represent it?
4. **Source-encoding failure.** Is it the incident-bin discretisation of the NEE source term (bin level 0.52), or the excursion operator's isolated-sphere and discretisation assumptions (flux +7.5 %)?
5. **Rough transmission.** Is there a counting rule that is address-consistent and keeps the meaning of LOW / HIGH? R1x is consistent but only diagnostic.
6. **Null-interface shift.** Is the R1 ownership shift of an invisible interface (1.2 points on the receiver) acceptable for an ownership contract?
7. **Coarse-layout precision.** Would the coarse-layout receiver miss (0.070 ± 0.024) stay outside parity at the required precision?
8. **Unmeasured stages.** Learned feasibility, frozen-weight dynamic response, opaque retention by a shared learned model, and runtime.
9. **Generality.** Untested here:
   - other shapes (SPR is defined for the sphere only);
   - several dielectric objects;
   - other IORs and roughness values;
   - thin slabs beyond Stage A / B;
   - moving lights through glass.

## 16. Reproducibility

- **Code and protocol.** Commit `42ffdff9` on `ecro_dielectric`: `experiments/ecro_d01/` and `experiments/ecro_d01/protocol/d01.json`. The XDT tracer used by the Stage B stack check is `experiments/ecro_diel_xdt/tracer_xdt.py`, unchanged.
- **Environment.** LabServer69, RTX 3090 24 GB, driver 550.54.15; venv `~/NeuralShaderDemo/external/8dna26/.venv` (Mitsuba 3.5.1 `cuda_ad_rgb`, Dr.Jit 0.4.6, torch 2.3.1). The chain logs the versions and every `D01_*` variable on its first lines.
- **Run.** One detached chain on a fresh root, from the deployed commit:
  ```bash
  cd ~/rest_d01/repo/experiments/ecro_d01
  setsid nohup bash chain_d01.sh /home/nd/rest_d01/primary 1 0 > ~/rest_d01/primary.out 2>&1 < /dev/null &
  ```
  Every stage decision is taken by the chain from the frozen rules. Markers: `ALLDONE`, `FAILED`, `STOP_<stage>`.
- **Figures and package.**
  ```bash
  python experiments/ecro_d01/fig_d01.py ROOT FIGDIR                                # on LabServer69
  python experiments/ecro_d01/package_d01.py results/ecro_d01/primary OUTCOME.txt   # local, from the repository root
  ```
- **Hashes.** `evaluation/119A/manifest.json` lists the sha256 of every package file; `raw_results_sha256_labserver69.txt` lists the raw run files on LabServer69.
- **Seeds.** Fixed in the protocol and the job plans (camera seeds 0 / 1, table replicas 0 / 1, fit seeds 1 / 2, training seeds 11901 / 11902).

- **Run record.** Primary chain 2026-12-04 19:24:24 → 23:40:44 (LabServer69 clock):
  - 432 jobs in 7 job files, 0 failed, no retries;
  - stage timings in §10;
  - no protocol deviation (§11).
- **Close-out commit.** It adds:
  - this worklog;
  - `evaluation/119A/`;
  - the branch-local Architecture coverage note;
  - the one-line package presentation fix (§11).

  It is not pushed. Nothing is merged into `main` or `ecro_lr3_adapter`.
