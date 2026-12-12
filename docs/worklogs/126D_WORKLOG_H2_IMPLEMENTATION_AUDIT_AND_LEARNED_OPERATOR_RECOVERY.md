# Worklog — WL126D H2 Implementation Audit, Learned Operator Recovery and Conditional Closure (2026-12-12)

## 2026-12-12 KST · Scope and classification

WL126D is a suffix continuation of WL126 / WL126B / WL126C under the owner's brief
"H2 Implementation Audit, Learned Operator Recovery and Conditional Closure". It audits the
WL126B/C implementation, recovers the physical functional contract where the audit
requires it, rebuilds the Stage C learned workload, and continues through the learned H2
chain, integrated HIGH and a frozen-weight geometry edit only through passing internal gates.
The suffix class follows the numbering policy: it resolves the residual uncertainty of the
WL126 line under the preserved H2 contracts (native parent patches, 64 bins, eight relation
rays per address, native LOW and Q/P global tail) and introduces no new architecture
hypothesis.

Working branch `ecro_lr3_adapter`, base `8f639232`. WL126B and WL126C files are present
in the working tree but are uncommitted work of another session; WL126D reads them and
does not edit them. New code lives in `experiments/ecro_dft126d/`, raw results in
`results/dft126d/`, reviewer material in `evaluation/126D/`.

Historical evidence preserved without rewrite: WL126 Stage A admitted `A4_local441`,
Stage B `STOP_NATIVE_COMPOSITION`; WL126B `STOP_NEW_INCIDENT_PHYSICAL_LIMIT`;
WL126C Stage B' `PASS_STAGE_B_PRIME` and Stage C
`STOP_LEARNED_H2_INFORMATION_OR_OPERATOR_LIMIT`. Any change of interpretation is recorded
below as a scoped amendment of interpretation, not as a change of those records.

## 2026-12-12 KST · Stage 0 implementation audit

### Method

The audit read the WL126/B/C code, protocols, worklogs, machine evidence and checkpoints,
and replayed WL126C with its historical seeds using the unchanged WL126C functions
(`experiments/ecro_dft126d/audit126d.py`; output `results/dft126d/audit/`). The replay adds
measurements beside the historical ones; it changes no historical artifact. Local RTX 5080,
22 s for the Stage B' replay and 10 s for the Stage C replay.

### Reproduction

- **Stage B' reproduces exactly.** All historical WL126C field-L1 and narrow-action values
  for N5 / N7 / E2 T0 / E2 T1 stress and opaque cohorts replay to the printed precision.
- **Stage C reproduces only approximately.** The checkpoints replay the joint P4 held action
  error (0.1349 vs 0.1347; 0.1485 vs 0.1483) but the scalar / rank controls differ by up to
  15 % (scalar 0.0233 vs 0.0268) and the seed-126302 held target range is 0.0286 vs the
  recorded 0.0251. `learn126c.py` was modified at 17:50:08, after the results
  (17:48:51–17:49:03); the code on disk is not the code that produced the numbers.
  No global torch seed is set, so initialisation and minibatch order are not reproducible;
  the "seeds" seed only the datasets.
- **Provenance.** WL126C provenance names `results/dft126b/primary/physical` as its physical
  source; that directory is empty. The cohort groups are recomputed from geometry and match
  the WL126 primary metadata used by the replay (all four fixtures).
- **Freeze order.** `protocol126C.json` was written at 17:49:27, after all WL126C evidence
  (17:46:56–17:49:03), and records the outcomes. It is not a prospective freeze.

### A. Physical references

- Per-ray SSS references (N5/N7) carry two independent stochastic halves; their pointwise
  noise floor on the WL126C held stress banks is 6.08 % (N5) and 5.67 % (N7). The E2
  one-event ER reference is deterministic per ray; `physical126.response` returns the same
  estimate twice (`np.stack((a,a))`), so E2 "halves" are identical by construction and cannot
  measure E2 precision.
- The WL126C protocol declared "independent reference halves must agree within 10 %" but
  `incident126c.py` never computes it. The replay measures the same estimand on the two
  independent 128-ray banks WL126C already traced (fit and held banks of the same receivers).
  Direct receiver-action bank split on the stress cohorts:

| Action | N5 | N7 | E2 T0 | E2 T1 |
|---|---:|---:|---:|---:|
| diffuse (single cosine) | 8.3 % | 2.5 % | 31.2 % | 31.1 % |
| shifted lobe | 16.7 % | 14.1 % | 12.9 % | 8.4 % |
| narrow lobe | 18.1 % | 16.1 % | 26.3 % | 8.0 % |
| correlated lobe | 18.4 % | 8.6 % | 22.0 % | 31.0 % |

  On the E2 opaque cohorts the directional actions are 1e-4–1e-3 of the diffuse action and
  their split is 55 %–2.3e5 %, so those relative errors (WL126C prints up to 5.9e9) are
  ill-conditioned, not measurements. E2 T1 opaque field L1 is likewise degenerate
  (held-bank truth nearly zero where the fit bank saw a bright hit).
- Disposition: the per-ray physical fields are credible; the receiver-action estimands at
  128 rays per address are **not qualified** under WL126C's own 10 % rule on most stress
  actions and all E2 diffuse actions.

### B. Receiver action from physical responses

Actions are computed from the held bank's physical incident samples with test functionals:
four bilinear spatial probes for diffuse response and three Gaussian receiver lobes. The
lobes are synthetic test kernels applied to real fields, not the scenes' Lambertian receiver
BRDFs. The WL126C diffuse probe multiplies the bank measure `ww = cos(theta) d(omega)` by
cos(theta) again (`incident126c.py:192,203`), so its "Lambertian" action is cos²-weighted.
Correcting the measure changes the values by at most a few points
(N5 stress P4 0.115 → 0.109) and changes no ordering.

### C. Scalar64 + dense control

Stage B' P1 is the bin-mean projection of the **held** bank evaluated on the same held
bank, while P2–P4 are fitted on the fit bank and evaluated on the held bank. With P1 fitted
on the fit bank the stress field L1 changes by ≤ 0.04 except on the degenerate E2 T1 opaque
cohort. Stage B' has no scalar sender → dense coupling → scalar receiver composition. Stage C
"scalar" is a `Linear(64 → 4)` regression with no coupling.

### D. Measures, projection, normalisation, cosine factors and coordinates

- Diffuse cos² factor (B).
- The synthetic test fields of `incident126c.py` express azimuth as a fraction `p ∈ [0,1)`;
  the real receiver lobes use radians `phi = 2πp − π`; the two lobe sets are different test
  functions. The synthetic receiver action is never computed: the `synthetic_action` gate is
  a verbatim copy of the `synthetic_field` gate (`incident126c.py:341–352`).
- P4 is projected by the 48-step projected-gradient non-negative fit anchored to bin means
  (`ports126.positive_fit`). It is a valid oracle capacity probe but not a linear projection:
  the clamp makes the incident state non-linear in the source field, contrary to the H2
  source-linearity contract for a runtime state. It fits 441 coefficients per bin from 128
  samples per bin; 11.5 % of coefficients are unobserved.
- The protocol's field gate requires a 10 % gain against P1, P2 and P3; the code tests P3
  only. The replay shows P4 also beats P1 and P2 by more than 10 % on every stress fixture,
  so this omission does not change the field outcome.
- WL126B `incident126b.real_basis_case` fits each bank in-sample and averages predictions and
  truths of two banks whose ray coordinates differ, so its "pointwise L1" is not a held
  reconstruction error. WL126B's synthetic "scalar64" arm one-hot encodes only the four
  cosine rings (`h2_126b.py`, `(q[:,2]*4).floor()`), not 64 bins; its learned "rank16" is a
  full 64 × 64 linear map.

### F. Comparison compatibility

- WL126C's `P3_incident256` is `Basis("sh", degree=5, xy=3)`: 3 × 3 spatial hats × SH
  degree 5 = **324** coefficients (WL126 Stage A arm A3_xy3_SH5), not WL126B's 256-coefficient
  4 × 4 × SH3 candidate. Measured with held evaluation the WL126B 256 basis is worse than the
  324 basis on N5/N7 and similar on E2 (N5 stress field 1.708 vs 1.548); P4 beats both.

### E. Are the Stage C sender and receiver functional operators?

No. `learn126c.py` does not implement the H2 chain alpha → b → e → L:

1. **No functional source.** `FunctionalSender` receives `train["scalar"]`, the 64 scalar bin
   means, exactly the input of the scalar and rank controls. No arm sees the functional
   source.
2. **The source family removes the scalar information on purpose.** `build_dataset` subtracts
   each bin's mean and adds 0.5 (`y = (y − mean_by_bin + 0.5).clamp_min(0)`), so every bin mean
   is ≈ 0.5: across samples the per-bin standard deviation is 0.006 (seed 126301) and 0.010
   (126302); 1.7–2.7 % of points are clamped. The input is nearly constant.
3. **The target is predictable only from functional information that no arm received.** On the
   held split a constant predictor (training-target mean) scores 0.0171 / 0.0188, better than
   every recorded arm (scalar 0.0269 / 0.0229, rank16 0.0334 / 0.0227, P4 0.135 / 0.148).
   Ridge regression from the scalar input is no better than constant (0.0157–0.0208).
   Ridge regression from the true local441 coefficients reaches 0.0040 / 0.0045, so the
   workload contains functional information that the experiment withheld from all arms.
4. **No geometry coupling.** The sender output feeds a receiver MLP directly; there is no
   C_F(G) step.
5. **Non-linear receiver.** The receiver is a SiLU MLP on 28,224 inputs producing four
   mass-normalised action scalars; neither the operator nor the target is linear or
   homogeneous in the source.
6. **Capacity / data.** Sender 7.27 M and receiver 14.52 M parameters trained on 96 samples
   for 200 steps (the trace records steps 0 and 199; the script default is 400).

### F (continued). Rank controls

The Stage C "rank16" / "rank256" controls are `Linear(64 → r) → Linear(r → 4)`. With four
outputs a rank of 16 or 256 is no constraint: all three controls are unconstrained linear
regressions from the same near-constant input, and their differences are optimisation noise
(rank256 0.086 / 0.121 at 200 Adam steps). They are not comparable to the native rank-16
intrinsic response M = A Cᵀ.

### G. Training defects

No global seed; code modified after the run; no validation split, plateau rule or
normalisation; equal weights on coefficient and action losses; controls trained full-batch and
P4 in minibatches of 32 from 96 samples. None of these is the binding defect; items E.1–E.4
make the comparison uninformative regardless of optimisation.

### H. Worklog accuracy

- WL126C states that synthetic receiver-action gates passed; the synthetic action was not
  computed (gate copy, D).
- WL126C states "physical receiver action: PASS"; the action estimands were not qualified (A).
- WL126C's protocol file post-dates its evidence and the provenance points at an empty
  directory (Reproduction).
- WL126C's held-target-range values and the STOP outcome under its own gate are recorded
  correctly. Its interpretation ("learned H2 information/operator limit") is not supported by
  the implementation (E).
- WL126B's worklog correctly attributes the 0.80–1.31 % B2 values to WL126 primary evidence;
  its own development replay gave 7.6–14.9 % (dev-level fits), which the worklog does not
  tabulate.

### Audit disposition

| Item | Finding | Class |
|---|---|---|
| A | per-ray fields credible; action estimands unqualified at 128 rays/address | NUMERICAL_LIMIT of the WL126C estimator |
| B | actions use real fields; diffuse measure cos² | IMPLEMENTATION_DEFECT (minor) |
| C | P1 fitted in-sample; no scalar composition | IMPLEMENTATION_DEFECT (minor) |
| D | synthetic action gate copied; P4 projection non-linear; WL126B held metric invalid | IMPLEMENTATION_DEFECT |
| E | Stage C is not an H2 learned chain; scalar-only input; no coupling | INVALID_EXPERIMENT for the learned-H2 question |
| F | P3 is 324 not 256; rank controls unconstrained | IMPLEMENTATION_DEFECT |
| G | unseeded, code changed after run | reproducibility defect |
| H | overstated action PASS; post-hoc protocol | worklog inaccuracy |

### Scoped interpretation amendment for WL126C (append-only)

The recorded WL126C outcomes stand as records: Stage B' `PASS_STAGE_B_PRIME`, Stage C
`STOP_LEARNED_H2_INFORMATION_OR_OPERATOR_LIMIT`, its distinguishability gate failure
(held range 0.0259 / 0.0251 < 0.10) and its arm numbers. Their interpretation is narrowed:

- **Stage C** did not instantiate a learned functional sender, geometry coupling or functional
  receiver, and withheld all functional information from every arm. It is an invalid test of
  the learned H2 operator; its numbers say nothing about learned functional transport capacity
  or an information limit. It remains WORKLOAD_UNQUALIFIED by its own gate.
- **Stage B'** field result reproduces: the bin-local positive A4_local441 incident
  representation reconstructs held stress incident fields better than scalar64, incident16,
  the 324-coefficient SH arm and WL126B's 256-coefficient arm on all four fixtures, while
  absolute pointwise errors stay at 89–124 % (noise floor 6 % SSS, 0 % E2) and its projection
  is non-linear. The receiver-action PASS is not qualified by precision and must be re-measured
  (WL126D Stage B'').

## 2026-12-12 KST · Stage B'' design and pre-freeze review

Stage B'' re-measures the physical functional contract with the Stage 0 defects removed
(`experiments/ecro_dft126d/physical126d.py`, protocol section `stageBpp`):

- Independent construction (half A) and evaluation (half B) banks: 32 banks per half on E2,
  16 on N5 / N7 (WL126C used one 128-ray bank per address). Every arm and P1 are fitted on
  half A and scored against the direct physical half-B action; `precision_split` is the
  half-A vs half-B direct action difference and qualifies an estimand at <= 0.10.
- Arms: P1 scalar64, P2 incident16, both P3 definitions (WL126B 256 = 4x4 x SH3 and the
  324 = 3x3 x SH5 arm WL126C actually ran; gates use the stronger), P4L local441 as a
  linear normalised hat-moment projection (primary) and P4n, the historical non-linear
  positive fit (diagnostic only).
- Sources: physical per-ray outgoing, frozen WL126 Stage A A4_local441 outgoing and A0
  scalar64 outgoing evaluated at exact sender endpoints (the physical scalar and functional
  chains of the native coupling, no learned component).
- Actions: the WL126C test functionals with the single-cosine diffuse measure.

A code-review subagent read the code and protocol before the freeze. Its findings and
dispositions:

| Finding | Disposition |
|---|---|
| Decision table incomplete: three gates mapped to no outcome, no precedence, ambiguous G_chain / coverage | rewritten: INVALID > STOP > INCONCLUSIVE > PASS, every gate instance required, one qualified contradiction suffices for STOP; `decide()` evaluates the stored JSON |
| Half-B bank seeds equal `reference_sender`'s internal second-stream seeds of half A (shared stride 1000003; inherited from WL126 / WL126C) | half stride changed to 2500027; enumeration over primary and dev seeds finds no PCG or Sobol coincidence |
| Inherited gates weakened (narrow only where qualified, coverage exemption, P3 comparator changed to the weaker 256 arm) | coverage exemption removed; the inherited narrow gate applies on all four stress fixtures and an unqualified instance makes the stage INCONCLUSIVE, never PASS; P3* = min(256, 324) |
| Ratio gates ignore the half-to-half noise floor | a failing ratio instance is a FAIL only if comparator >= 2 x precision_split (field: >= 2 x pointwise noise floor); otherwise UNRESOLVED (INCONCLUSIVE) |
| field L1 averaged per receiver, protocol said pooled | pooled numerator / denominator over receivers |
| Existing JSON silently reused, no run configuration recorded | run configuration stored and asserted |
| Diagnostics (odd-m nested split, E2 noise floor zero, mixed-unit magnitude ratio) | nested split by whole banks; floor documented; magnitude ratio removed |

The new gates G_directional and G_chain use 0.9x on E2 and non-inferiority (+0.03) on the
SSS fixtures, because the SSS exitance of this regime is near-isotropic (WL47); the
inherited 0.9 x P3* narrow gate still applies on all four fixtures.

Development smoke (dev seeds, 3 banks, E2_T0 and N5; not evidence): linearity contract
superposition 5.5e-8, zero exact, constant 2.4e-7, positive; the evaluator runs on every
gate path. With 3 banks the E2_T0 stress diffuse and correlated estimands have split
0.24 / 0.23 (unqualified); 32 banks are expected near 0.07 if the split scales as 1/sqrt(m).

## 2026-12-12 KST · Stage B'' result

Freeze commit `6dafc442`. Primary run `results/dft126d/stageBpp` on the local RTX 5080 (the WL126
stack asserts it), E2 fixtures about 15 s each, N5 / N7 77–110 s.

**Frozen decision: INCONCLUSIVE.** 50 gate instances passed, 0 failed, and 3 were NOT_QUALIFIED.
All three are N5 stress narrow. Its half-to-half precision split was 0.127 at 16 banks per half,
above the 0.10 rule. Its inequalities held: 0.114 vs bound 0.346.

**Amendment A1** (commit `2ebee250`, committed before the re-measurement) changes execution only:

- It re-measures N5 alone at 64 banks per half on the fresh seed base 1266801.
- Gates and rules are unchanged, and it ran once.
- It cannot turn a FAIL into a PASS.

Result `results/dft126d/stageBpp_A1`: N5 stress splits 0.008 / 0.007 / 0.027 / 0.004. The 16-bank
narrow split of 0.127 was a high draw; the 1/sqrt(m) expectation for 64 banks was about 0.064.
**Decision with the amended N5: PASS** (53 / 53 instances pass, none unresolved or unqualified).
The original INCONCLUSIVE decision file is kept unchanged.

Stress cohort, physical sources (half-A construction, half-B evaluation; relative L1). Field L1 is
pointwise; P3* = the stronger of the 256- and 324-coefficient SH arms:

| Fixture | precision split d / s / n / c | field P1 / P2 / P3 / P3c / P4n / P4L |
|---|---|---|
| N5 (A1) | 0.008 / 0.007 / 0.027 / 0.004 | 1.32 / 1.93 / 1.83 / 1.61 / 0.71 / 0.86 |
| N7 | 0.007 / 0.015 / 0.047 / 0.014 | 1.10 / 1.54 / 1.17 / 0.97 / 0.54 / 0.66 |
| E2_T0 | 0.053 / 0.024 / 0.033 / 0.054 | 1.76 / 2.38 / 2.90 / 3.19 / 1.04 / 1.20 |
| E2_T1 | 0.040 / 0.019 / 0.041 / 0.036 | 1.60 / 2.30 / 2.74 / 2.96 / 0.95 / 1.10 |

| Fixture | kind | P1 | P3* | P4n | P4L | chain A0 + P1 | chain A4 + P4L |
|---|---|---|---|---|---|---|---|
| N5 (A1) | diffuse | 0.128 | 0.008 | 0.117 | 0.044 | 0.179 | 0.044 |
| N5 (A1) | shifted | 0.274 | 0.413 | 0.097 | 0.018 | 0.361 | 0.014 |
| N5 (A1) | narrow | 0.399 | 0.412 | 0.134 | 0.036 | 0.428 | 0.030 |
| N5 (A1) | correlated | 0.267 | 0.537 | 0.062 | 0.096 | 0.301 | 0.089 |
| N7 | diffuse | 0.165 | 0.007 | 0.100 | 0.055 | 0.273 | 0.054 |
| N7 | shifted | 0.440 | 0.610 | 0.135 | 0.029 | 0.262 | 0.022 |
| N7 | narrow | 0.129 | 0.316 | 0.181 | 0.050 | 0.178 | 0.072 |
| N7 | correlated | 0.197 | 0.415 | 0.094 | 0.052 | 0.101 | 0.059 |
| E2_T0 | diffuse | 0.166 | 0.053 | 0.226 | 0.069 | 0.379 | 0.066 |
| E2_T0 | shifted | 1.817 | 418.9 | 0.253 | 0.079 | 2.853 | 0.081 |
| E2_T0 | narrow | 1.465 | 54.87 | 0.233 | 0.122 | 1.934 | 0.126 |
| E2_T0 | correlated | 0.799 | 150.1 | 0.207 | 0.058 | 1.701 | 0.060 |
| E2_T1 | diffuse | 0.134 | 0.040 | 0.174 | 0.060 | 0.181 | 0.057 |
| E2_T1 | shifted | 2.038 | 5.069 | 0.176 | 0.077 | 4.038 | 0.087 |
| E2_T1 | narrow | 0.724 | 2.583 | 0.138 | 0.044 | 1.391 | 0.043 |
| E2_T1 | correlated | 1.195 | 2.349 | 0.156 | 0.040 | 2.477 | 0.051 |

Observations (descriptive):

- **Directional receiver actions.** On every fixture the linear local441 incident projection P4L
  reproduces the directional actions within 0.018–0.122. Scalar64 and the SH arms are 0.13–2.0 and
  0.3–419 respectively. The SH arms ring on the narrow E2 field.
- **Negative fractions.** P4L and P4n are never negative. P2 / P3 / P3c have negative fractions of
  0.07–0.27.
- **Diffuse probes.** The SH arms are best here (0.007–0.053). P4L is 0.044–0.069, better than
  scalar64 (0.128–0.166) but not the best diffuse representation.
- **Projection.** The linear projection P4L beats the historical non-linear fit P4n on receiver
  actions in 15 of 16 cells (all kinds); the exception is N5 correlated. P4n is better on pointwise field L1.
- **Physical chain.** Frozen A4 outgoing plus P4L reproduces the physical-source P4L actions within
  0.022. The frozen scalar chain A0 + P1 is 0.10–4.0.
- **Pointwise error.** Field L1 stays at 0.66–1.20 for P4L on every stress fixture: the
  per-ray incident field is not reproduced pointwise. Only the measured receiver functionals are.
- **Unobserved hats.** 10.7 % of local hats are never observed, a structural effect of the bin-0
  z range (the review confirmed these hats are never read at receiver samples).

## 2026-12-12 KST · Stage C0 design and pre-freeze review

Stage C0 (`experiments/ecro_dft126d/workload126d.py`, protocol section `stageC0`) builds the
workload that WL126C Stage C lacked. Its contract is P_scalar(L_a) = P_scalar(L_b) while
T_physical(L_a) ≠ T_physical(L_b):

- **P_scalar** is the native ECRO scalar source s[p, bin].
- **The functional encoding** is the WL125B 441 hat moment alpha.
- **T** is the 21 receiver test functionals of the physical single-flight incident field on 16
  Lambertian receivers, on paired dense banks: 64 per half on E2, 32 on SSS.

| Family | Class | Construction |
|---|---|---|
| BEAM | physical operator, constructed illumination | known collimated fields on the actual E2 glossy panel with the actual ER closure; 15 bin groups around the receivers' mirror directions x 3x3 within-bin directions x 5 spatial masks = 675; exact scalar equality within a group |
| SYNTH | synthetic | the same sources, analytic Phong 200 response |
| SYNTHL | synthetic diffuse control | the same sources, Lambert response (no within-bin direction information) |
| BEAMD | physical operator, constructed illumination | BEAM on the glossy floor cohort (10 bins, 450) |
| LIGHT | real-scene variation | E2 point light moved over a Sobol box (128, 32 held), one-event ER with shadowing |
| SSS_N5 / SSS_N7 | real-scene variation | point light moved +-0.5 m (64, 16 held), one-event SSS reference (2 x 128 draws); atoms on all 32 sphere patches |

The held splits are fixed by rule: three panel bins and two floor bins are held whole; three of
the nine within-bin directions are held in the other bins; the last quarter of each light family
is held.

**Statistics.** The protocol computes:
- half-to-half precision;
- the scalar ambiguity floor, the irreducible error of any predictor from the shared scalar,
  separately for direction-only, mask-only and whole-address subgroups;
- pooled pairwise ranges per half;
- linear functional-vs-scalar ridge witnesses.

**Gates.** G_exact, G_equivalence, G_control (the SYNTHL direction-only floor must vanish),
G_precision, G_direction (BEAM, within-bin direction alone, range >= 0.10 on both halves and
floor >= 2 x precision) and G_real (a real-scene family with a qualified directional kind).

**SSS reference.** It uses a copy of `reference_sender` with a 2^21-lane launch budget (dev check:
same mean 0.1260 vs 0.1259, about 10x faster). Rays are concatenated per part and re-intersected,
with the hit position asserted equal.

**Pre-freeze review (subagent) and dispositions:**

| Finding | Disposition |
|---|---|
| Spatial masks split the 16 fixed native source points 9/7 and 7/9 at 0.5, so members with equal s differed by up to 1.29x in physical power (false functional information) | split lines moved to a = 9/16 and b = 6/16, where the point counts equal 16 x area exactly (asserted); the lit part carries E / area, so the physical and native patch means both equal E |
| The "directional" range could be met by masks alone; SYNTH / SYNTHL unused | statistics per direction-only / mask-only / address subgroup; G_direction uses direction-only subgroups; SYNTHL is a gated negative control |
| Median of per-group ratios lets near-zero groups pass | pooled pairwise ranges, required on each half |
| G_real trivially met | requires a qualified directional kind; the protocol states that real-scene families are gated on precision only and that their witness gap bounds interpretation |
| CV folds aligned with masks | shuffled folds with a fixed seed |
| npz insufficient for later stages; SSS atoms only on the cohort | per-half bank geometry digest (deterministic regeneration); SSS atoms / s on all 32 sphere patches |
| Seed rule text, range-definition label, dev flag, stale-JSON identity, held_bin witness, equivalence check, documentation | fixed: text corrected (no PCG collision in the reviewer's enumeration), new range labelled as new, any dev option makes a run dev, run identity includes protocol / script hashes, held_bin witness not applicable, random-value equivalence per kind, room bounds and 2 x 128 draws documented |

Development smoke (dev seeds, 2 banks, 8 configurations per split; not evidence):
- every gate path runs, and the equivalence check is <= 7e-8;
- the exact-scalar deviation is 1.2e-7;
- the SYNTHL direction-only floor is exactly 0;
- at 2 banks, BEAM precision of 0.25–0.39 leaves it unqualified.

## 2026-12-12 KST · Stage C0 result

**Execution.**
- Primary run: `workload126d.py results/dft126d/stageC0` at commit 966c4023, local RTX 5080
  (owner's placement decision).
- The first attempt completed six families. While building the SSS_N7 cohort it stopped on a
  Dr.Jit OptiX module compile failure: `jit_optix_compile` returned compilation state 0x2363
  (`stageC0.log`, exit file `stageC0.exit`, 127). At that time C1 development jobs were sharing
  the GPU (about 15.9 of 16.3 GB in use).
- This was an execution failure; no evidence came out of it. The run was resumed unchanged:
  - `stageC0_resume.log`, exit 0;
  - `workload126d.py`, `physical126d.py` and the `stageC0` protocol section were verified
    identical to 966c4023;
  - the six completed families were reused through the run-identity check;
  - SSS_N7 ran from scratch.
- Development jobs then ran under a per-process memory cap.

**Decision: QUALIFIED** (`results/dft126d/stageC0/decision_stageC0.json`).

| Gate | Result |
|---|---|
| G_exact | exact-scalar deviation 1.2e-7 on every beam family |
| G_equivalence | fast functionals vs `physical126d.actions` <= 2.4e-7 |
| G_control | SYNTHL direction-only floor exactly 0 for every kind |
| G_direction | BEAM shifted, narrow and correlated are direction-distinguishable |
| G_real | LIGHT, SSS_N5 and SSS_N7 each have qualified directional kinds |

Precision (half A vs half B, held configurations), diffuse / shifted / narrow / correlated:

| Family | Configs (train / held) | Precision |
|---|---|---|
| BEAM | 360 / 315 | 0.029 / 0.051 / 0.062 / 0.075 |
| SYNTH | 360 / 315 | 0.044 / 0.059 / 0.064 / 0.093 |
| SYNTHL | 360 / 315 | 0.012 / 0.056 / 0.073 / 0.077 |
| BEAMD | 240 / 210 | 0.006 / 0.142 / 0.579 / 0.233 (directional kinds unqualified; lobe magnitudes 2e-9 to 1e-5) |
| LIGHT | 96 / 32 | 0.040 / 0.020 / 0.033 / 0.038 |
| SSS_N5 | 48 / 16 | 0.011 / 0.015 / 0.017 / 0.009 |
| SSS_N7 | 48 / 16 | 0.004 / 0.022 / 0.056 / 0.048 |

BEAM subgroup statistics (pooled pairwise range on half A / half B; scalar ambiguity floor):

| Subgroup | diffuse | shifted | narrow | correlated |
|---|---|---|---|---|
| direction only: range | 0.48 / 0.48 | 1.06 / 1.06 | 0.84 / 0.84 | 1.14 / 1.14 |
| direction only: floor | 0.278 | 0.599 | 0.486 | 0.623 |
| mask only: floor | 0.090 | 0.149 | 0.156 | 0.169 |
| whole address: floor | 0.300 | 0.633 | 0.553 | 0.656 |

Linear ridge witnesses: trained on half A of the train configurations, scored on held
configurations against half B.

| Family / split | Functional alpha | Scalar s |
|---|---|---|
| BEAM held_member | 0.266 / 0.437 / 0.549 / 0.455 | 0.311 / 0.751 / 0.727 / 0.754 |
| SYNTHL held_member | 0.014 / 0.065 / 0.076 / 0.086 | 0.031 / 0.208 / 0.142 / 0.169 |
| BEAMD held_member | 0.096 / 0.331 / 0.877 / 0.359 | 0.301 / 0.507 / 0.946 / 0.535 |
| LIGHT held | 0.165 / 0.155 / 0.154 / 0.162 | 0.226 / 0.135 / 0.139 / 0.145 |
| SSS_N5 held | 0.293 / 0.309 / 0.316 / 0.303 | 0.092 / 0.084 / 0.083 / 0.089 |
| SSS_N7 held | 0.397 / 0.398 / 0.389 / 0.384 | 0.168 / 0.170 / 0.179 / 0.174 |

**Observations.**
- The constructed physical-operator workload is qualified as the contract requires. On BEAM,
  members that share the native scalar exactly differ by 0.84–1.14 pooled (directional kinds),
  from the within-bin direction alone. Their scalar floor (0.49–0.62) is 8–12 times the
  precision.
- On the BEAM held_member split, the linear functional witness beats the linear scalar witness
  on every kind. Against 0.9 x the whole-address floor over all held configurations it is below for
  shifted (0.437 vs 0.570) and correlated (0.455 vs 0.590), but not for narrow (0.549 vs
  0.498). C1 recomputes the floor on held_member alone.
- The real-scene families are precision-qualified. On them the linear functional witness does
  not beat the scalar witness:
  - on LIGHT the directional kinds are within 0.02;
  - on SSS_N5 / N7 the high-dimensional alpha ridge (48 training configurations) is 2–3 times
    worse than the scalar ridge.
  - By the C0 interpretation rule, real-scene families provide no linear-witness evidence for
    functional information. Their C1 role is the non-inferiority gate.

## 2026-12-12 KST · Stage C1 design, development and pre-freeze review

Stage C1 (`experiments/ecro_dft126d/learn126d.py`, protocol section `stageC1`) trains the
learned chain on the qualified C0 workload:

    alpha = FunctionalSourceEncoding(source)      WL125B 7x7 spatial x 3x3 within-bin hat moments
    b     = LearnedFunctionalSender(alpha)        local441 coefficients (3x3 spatial x 7x7 angular per native bin)
    e     = QualifiedGeometryCoupling(G, b)       b at the regenerated half-A dense-bank hits, then Stage B'' P4L
    T     = LearnedFunctionalReceiver(e)          the 21 Stage B'' receiver test functionals

Every learned operator is linear in its input and non-negative. No oracle outgoing is used as
learned output, and no explicit transport replaces the learned sender.

**Sender family.** b = sum over r < 2 of S_r(x_o, x_i) A_r(w_i, w_o), applied to the input.
- S is an MLP over node-pair geometry.
- A is either exp(MLP) over direction-pair features or a rank-l product of softplus factors.
- The scalar arms use the same family on patch-centre / bin-centre nodes.
- SS, SF, FS and FF have identical sender parameter counts. Receivers differ: 448 scalar
  densities vs an MLP of about 4e4 parameters, so FF vs SS is a joint effect of input
  information, output capacity and receiver capacity. The SF / FS arms and the receiver-only
  term separate these descriptively.

**Receiver.** T = albedo x sum over nodes of m_n g(node) e_n.
- m_n is the cosine-weighted bank quadrature measure of the node (geometry only).
- For the functional receiver, g = exp(MLP) over in-bin coordinates, position and direction
  with sin / cos features.
- For the scalar receiver, g is a free per-bin density.
- One scalar and one functional receiver per receiver cohort, trained full batch on projected
  physical half-A states of train configurations. Each cohort family gets an equal quota, and
  the loss is family-balanced.

**Supervision.**
- Modular sender, every arm alike: relative squared error to the physical C0 sender-query
  values, plus a family-balanced action loss. The action loss reads the sender output, coupled
  to the half-A bank, through the exact half-A receiver functionals and compares it with
  T half A of train configurations.
- The exact functionals appear only in this training loss. The composed chain is always read by
  the learned receiver.
- The sender is therefore fitted partly in the action space of the same 16 receivers. C1 does
  not measure transfer to other receivers.
- e2e arms train sender and receiver jointly on T half A only.
- Batches draw an equal number of configurations from each family of the group.

**Arms.**
- SS: scalar chain.
- SF / FS: output capacity without input information, and input information without output
  capacity.
- FF: proposed chain.
- FF_r16 / FF_r256: rank witnesses.
- SS_r16.
- e2e SS / FF: supervision attribution.
- Groups: E2 panel (BEAM + LIGHT), SYNTH, SYNTHL, BEAMD, SSS_N5, SSS_N7.
- Main arms SS and FF run with two seeds.

**Gates.**
- G_C1_direction: on BEAM held_member, FF ≤ 0.9 x min(SS, floor) for every C0
  direction-distinguishable kind, both seeds. The floor is the direction-only cross-half median
  floor: address and spatial mask fixed, only the within-bin direction varies. The address floor
  and the mean floors are reported alongside.
- G_C1_diffuse and G_C1_real: non-inferiority FF ≤ SS + 0.03.
- Decision precedence: STOP_LEARNED_OPERATOR_LIMIT > STOP_REPRESENTATION_LIMIT >
  STOP_NUMERICAL_LIMIT > INCONCLUSIVE > PASS.
- The C0 functional linear witness separates information that is present in alpha from
  information that is not.
- A non-finite training loss stops that run. The run is reported with `non_finite`, and its
  gate instances become NON_FINITE. Nothing is rescued.

### Development (train-internal split only)

A first 60-step plumbing smoke (untrained models) printed composed errors on four held
configurations per split before the development rule was written. Those numbers carry no
information and informed nothing but the code path. Every later development run evaluated only
a fixed fifth of each family's train configurations (`dev_split`).

| Finding (dev split) | Change before freeze |
|---|---|
| Receiver MLP over raw node directions: 0.42 train loss vs analytic P4L readout 0.06–0.14 (projection verified correct) | measure-weighted density m_n g(node); g = exp(MLP) with in-bin coordinates and sin / cos features; full-batch training |
| Per-configuration relative loss diverged (single configurations with vanishing lobe reference) | kind-balanced, batch-pooled relative L1 |
| Opaque-floor scalar receiver loss 1.3e5 from lobe kinds with magnitude 1e-9 | kind denominator floored at 1e-3 of the all-column magnitude |
| Scalar receiver MLP on 64 bin centres stalls in a collapsed-lobe minimum (0.515) | free per-bin density, which reaches the scalar optimum (0.397); this strengthens the scalar comparator |
| Sender A kernel did not learn the sharp glossy lobe from raw directions (FF composed 0.355 / 0.588 / 0.577 / 0.687) | two log-proximity features (mirror cosine, half-vector z), same for every full-operator arm: 0.232 / 0.452 / 0.454 / 0.400 |
| FF out of memory under a shared-GPU cap | checkpointed kernel chunks (identical values) |
| LIGHT directional kinds not learned at full length (FF 8000 steps 0.99 / 1.00 / 1.00); the learned receiver on physical hits reached 0.03 / 0.035 / 0.037, so the sender was the limit | family-stratified batches and family-balanced losses; sender action loss (table below) |

Sender-supervision diagnostic: dev split, 2000 steps, learned sender read by the exact actions,
dev_val vs T half B. LIGHT lobes are about 1e-4 of the diffuse magnitude, so a query L2 does
not see them.

| Loss | FF BEAM | FF LIGHT |
|---|---|---|
| query MSE, family-stratified | 0.252 / 0.336 / 0.358 / 0.377 | 0.132 / 0.551 / 0.463 / 0.550 |
| per-query relative L1 (rejected) | 0.999 / 0.997 / 0.997 / 0.996 | 0.925 / 0.087 / 0.071 / 0.110 |
| action loss alone | 0.333 / 0.259 / 0.376 / 0.309 | 0.132 / 0.076 / 0.088 / 0.090 |
| query MSE + action (adopted) | 0.264 / 0.207 / 0.260 / 0.268 | 0.130 / 0.069 / 0.075 / 0.083 |

| Loss | SS BEAM | SS LIGHT |
|---|---|---|
| query MSE | 0.328 / 0.984 / 0.890 / 1.251 | 0.382 / 3.316 / 1.410 / 5.185 |
| action loss alone | 0.354 / 0.713 / 0.788 / 0.674 | 0.432 / 0.157 / 0.155 / 0.179 |
| query MSE + action (adopted) | 0.330 / 0.721 / 0.769 / 0.733 | 0.380 / 0.158 / 0.155 / 0.179 |

With the adopted loss, the scalar chain reaches the scalar-information level in development.
Its LIGHT lobes are near the C0 scalar ridge (0.135–0.145 on held), so the non-inferiority
gates compare FF with a strong scalar chain.

Earlier development floors on the same split (E2 panel pooled, exact actions vs T half B):

| Sender | Composed error |
|---|---|
| physical | 0.038 / 0.060 / 0.087 / 0.085 |
| local441 moment oracle from half-A hits | 0.057 / 0.154 / 0.231 / 0.174 |
| scalar per-configuration query-mean oracle | 0.30 / 0.63 / 0.72 / 0.90 |

### Pre-freeze review

A code-review subagent read the code and protocol. Its findings and dispositions:

| Finding | Disposition |
|---|---|
| Receiver / e2e losses dominated by BEAM / SYNTH; LIGHT about 0.6 % of the directional loss | family-balanced losses, equal receiver quota per family, stratified batches |
| G_C1_direction used the address floor; a chain could pass by resolving the spatial mask alone | direction-only (group, mask) floor in the gate and in witness_beats_floor; address and mean floors reported |
| No non-finite handling (JSON writer rejects NaN), no per-run save | first non-finite loss stops the run; NaN written as null; NON_FINITE status and STOP_NUMERICAL_LIMIT; per-run JSON and checkpoints for resume |
| Physical hits regenerated in every evaluation | host cache per configuration |
| Previous cohort kept alive (out of memory at FLOOR) | released before the next cohort |
| Below-horizon row-0 stencil weight on spheres not reported | `below_horizon` diagnostic (sender Qh, receiver Pm) |
| Parity wording ("not a parameter-count effect", "every arm uses the same features"); rank-arm initial scale differed | wording corrected; rank factors start at softplus^2 = exp(-3) |
| Development runs computed floors on held targets | floors skipped in development runs |
| Run identity incomplete; receivers not resumable | C0 protocol, data and decision hashes, script hashes; output path asserted; receiver checkpoints reloaded with configuration and digest checks |

A second review read the changed code (family balance, sender action loss, rank initialisation,
non-finite handling, floors, resume, hit cache, below-horizon decoding, decision). It found no
blocking defect. It recomputed the floors on CPU against `workload126d.subgroup_stats`: the
maximum difference was 0. Its low-severity findings and their dispositions:

| Finding | Disposition |
|---|---|
| A run that stopped at a non-finite loss could still be gated on finite errors | values of a non-finite run, or of a modular run whose cohort receiver is non-finite, count as NON_FINITE |
| A reused per-run result was not checked against the current cohort receiver | the reused modular run must carry the current receiver digest |
| Identity did not hash the alpha-encoding / coupling / backend modules | every loaded module under `experiments/` is hashed |
| A development run could write into the primary output | asserted against |
| The receiver below-horizon share was a share of normalised Pm rows | weighted by the receiver node quadrature measure and renamed |
| Receiver checkpoints did not carry the run identity; writes not atomic | identity stored and asserted; atomic writes |

### Final development check (frozen code path, dev split)

8000 steps, learned receivers, composed chain, dev_val vs T half B (diffuse / shifted / narrow /
correlated), seeds 1268101 and 1268102. No run was non-finite.

| Group / arm | Seed 1268101 | Seed 1268102 |
|---|---|---|
| FLOOR SS | 0.312 diffuse | 0.312 diffuse |
| FLOOR FF | 0.084 diffuse | 0.077 diffuse |
| E2P SS, BEAM | 0.350 / 0.766 / 0.842 / 0.724 | 0.351 / 0.770 / 0.841 / 0.731 |
| E2P SS, LIGHT | 0.395 / 0.650 / 0.418 / 0.311 | 0.399 / 0.633 / 0.413 / 0.306 |
| E2P FF, BEAM | 0.231 / 0.185 / 0.239 / 0.219 | 0.231 / 0.189 / 0.225 / 0.225 |
| E2P FF, LIGHT | 0.096 / 0.026 / 0.036 / 0.044 | 0.099 / 0.029 / 0.035 / 0.045 |

BEAMD directional kinds are not precision-qualified in C0, so FLOOR is gated on diffuse only.
These are development numbers on train-internal configurations, not evidence. The primary run
evaluates the held splits once.

Run time per 8000 steps: about 410 s for E2 FF and about 650 s for FLOOR FF. The whole primary
run is expected to take about 3 hours on the local RTX 5080.

## 2026-12-12 KST · Stage C1 result

**Execution.**
- Freeze commit `7a837d2d`. Primary `results/dft126d/stageC1` on the local RTX 5080, launched about 20:20 KST.
- Exit 0 at 23:27:36. 36 runs; no run was non-finite.
- `decision_stageC1.json` sha256 `383bf994…`, `run_identity.json` `0f12a7cc…`.
- At 20:44:24, after 8 completed runs, the owner wanted to share the GPU with interactive use. The direct process was
  stopped at a run boundary and resumed through an execution wrapper, `c1_throttle.py`.
  - The wrapper is committed byte-identical as `experiments/ecro_dft126d/c1_throttle.py`; the executed copy was
    `results/dft126d/c1_throttle.py`, sha256 `a94cf81a…`.
  - It runs the frozen script unchanged through `runpy` and adds an optimizer-step post hook that reads a control
    file: a duty-cycle wait and a PyTorch allocator cap.
  - A development test showed the run identity is identical to a direct launch once the `__mp_main__` alias is
    reproduced; a first attempt without it was refused by the identity check. Receivers and completed runs were
    reloaded by digest.
  - In the same test, a run retrained through the wrapper at duty 0.5 reproduced the direct run's errors to four
    decimals (bit-level parameters differ, as between any two GPU runs).
- From 20:44 the wrapper ran at full speed. From 22:42:03 it ran at duty 0.5 with a PyTorch cap of 0.3 of VRAM, at
  the owner's request. That covers part of N7 SS seed 1268102 and both N7 FF runs.
- C1 `train_seconds` were therefore measured on a GPU shared with the owner's interactive use and, for those N7 runs,
  under the duty cycle. They are not an economics measurement.

**Frozen decision: PASS_LEARNED_H2_RECOVERY.** Direction-distinguishable kinds (from C0): shifted, narrow and
correlated. 23 of 23 gate instances passed; there was no FAIL, SEED_DISAGREE, NON_FINITE or NOT_QUALIFIED.

| Gate instance | FF (seeds 1268101 / 1268102) | Bound | Status |
|---|---|---|---|
| G_C1_direction BEAM held_member shifted | 0.194 / 0.189 | 0.569 | PASS |
| G_C1_direction BEAM held_member narrow | 0.180 / 0.178 | 0.476 | PASS |
| G_C1_direction BEAM held_member correlated | 0.198 / 0.195 | 0.587 | PASS |
| G_C1_diffuse BEAM held_bin / held_member | 0.256 / 0.255; 0.223 / 0.218 | 0.427; 0.378 | PASS |
| G_C1_diffuse LIGHT held | 0.109 / 0.114 | 0.415 / 0.412 | PASS |
| G_C1_real LIGHT held shifted / narrow / correlated | 0.026 / 0.027; 0.032 / 0.034; 0.041 / 0.041 | 0.483; 0.454; 0.290 | PASS |
| G_C1_diffuse SYNTH held_bin / held_member | 1.000 / 1.000 (both) | 1.03 | PASS (vacuous, see below) |
| G_C1_diffuse SYNTHL held_bin / held_member | 0.022 / 0.021 (both) | 0.062 | PASS |
| G_C1_diffuse BEAMD held_bin / held_member | 0.255 / 0.255; 0.269 / 0.266 | 0.372; 0.369 | PASS |
| G_C1_diffuse / real SSS_N5 held (d / s / n / c) | 0.032 / 0.035; 0.028 / 0.029; 0.035 / 0.037; 0.021 / 0.022 | 0.113; 0.207; 0.295; 0.209 | PASS |
| G_C1_diffuse / real SSS_N7 held (d / s / n / c) | 0.033 / 0.033; 0.035 / 0.036; 0.070 / 0.070; 0.063 / 0.063 | 0.172; 0.125; 0.198; 0.182 | PASS |

Bounds are given for the first seed; the second-seed bound differs by at most 0.003. G_C1_direction uses
0.9 x min(SS, direction-only floor). The binding term was the floor: 0.632 / 0.529 / 0.652 against SS
0.769 / 0.842 / 0.765. The C0 functional linear witness beats 0.9 x that floor for shifted and correlated but not for
narrow, so a narrow FAIL would have mapped to STOP_REPRESENTATION_LIMIT.

**SYNTH training collapsed (disclosed, decision not relabelled).**
- On SYN, the modular sender of both arms and both seeds ended at zero output: composed, sender-only and query
  errors are exactly 1.000.
- The training loss started at 36–46 (action term about 45, i.e. predictions about 45 times the target; BEAM started
  near 8). It fell to 1.25–1.8 and then settled at 2.0, the zero-output value of the two loss terms. The exp /
  softplus kernels were driven to zero and did not recover.
- The functional receiver on physical SYNTH hits is not the cause: FF receiver-only 0.049 / 0.069 / 0.071 / 0.093 on
  held_member.
- The frozen decision rule has no clause for both arms collapsing. The two SYNTH G_C1_diffuse instances therefore
  pass as 1.000 <= 1.000 + 0.03 and carry no information; the other 21 instances are informative.
- The 300-step all-group verification run had already shown SYN at 1.0. That output was not inspected before the
  freeze, and the full-length development check covered only E2P and FLOOR.

**Attribution (held splits; composed error, diffuse / shifted / narrow / correlated).**

| Arm | BEAM held_member | BEAM held_bin | LIGHT held | SSS_N5 held |
|---|---|---|---|---|
| SS (two seeds) | 0.348 / 0.769 / 0.842 / 0.765 | 0.397 / 0.538 / 0.593 / 0.501 | 0.385 / 0.453 / 0.424 / 0.260 | 0.083 / 0.177 / 0.265 / 0.179 |
| SS_r16 | 0.371 / 0.791 / 0.823 / 0.798 | 0.512 / 0.572 / 0.689 / 0.540 | 0.389 / 0.477 / 0.449 / 0.260 | 0.086 / 0.172 / 0.265 / 0.195 |
| SF (output capacity only) | 0.326 / 0.770 / 0.764 / 0.779 | 0.342 / 0.498 / 0.486 / 0.513 | 0.344 / 0.099 / 0.103 / 0.119 | 0.042 / 0.035 / 0.046 / 0.026 |
| FS (input information only) | 0.387 / 0.603 / 0.640 / 0.626 | 0.458 / 0.377 / 0.611 / 0.284 | 0.348 / 0.457 / 0.441 / 0.228 | 0.083 / 0.175 / 0.264 / 0.182 |
| FF_r16 | 0.367 / 0.304 / 0.313 / 0.352 | 0.493 / 0.228 / 0.327 / 0.190 | 0.232 / 0.024 / 0.036 / 0.043 | 0.035 / 0.024 / 0.032 / 0.017 |
| FF_r256 | 0.294 / 0.245 / 0.395 / 0.255 | 0.394 / 0.250 / 0.308 / 0.221 | 0.108 / 0.021 / 0.036 / 0.041 | 0.033 / 0.024 / 0.033 / 0.017 |
| FF (seed 1268101) | 0.223 / 0.194 / 0.180 / 0.198 | 0.256 / 0.134 / 0.176 / 0.129 | 0.109 / 0.026 / 0.032 / 0.041 | 0.032 / 0.028 / 0.035 / 0.021 |
| SS e2e | 0.922 / 0.846 / 0.841 / 0.874 | 0.943 / 0.507 / 0.629 / 0.532 | 0.984 / 0.114 / 0.297 / 0.169 | – |
| FF e2e | 0.551 / 0.654 / 0.538 / 0.776 | 0.553 / 0.267 / 0.250 / 0.310 | 0.665 / 0.042 / 0.055 / 0.052 | – |
| precision (half A vs B) | 0.030 / 0.052 / 0.061 / 0.076 | 0.029 / 0.046 / 0.064 / 0.069 | 0.040 / 0.020 / 0.033 / 0.038 | 0.011 / 0.015 / 0.017 / 0.009 |
| direction-only floor (median) | 0.261 / 0.632 / 0.529 / 0.652 | 0.314 / 0.413 / 0.398 / 0.455 | – | – |

Other groups:
- SSS_N7 held: SS 0.142 / 0.095 / 0.168 / 0.152 (seed 1268101), FF 0.033 / 0.035 / 0.070 / 0.063;
  precision 0.004 / 0.022 / 0.056 / 0.048.
- SYNTHL held_member (Lambert control): SS 0.032 / 0.260 / 0.335 / 0.242, FF 0.022 / 0.049 / 0.085 / 0.092;
  precision 0.012 / 0.056 / 0.073 / 0.077, equal to its direction-only floor.
- BEAMD held_member: SS diffuse 0.339, FF diffuse 0.269. FF sender-only diffuse is 0.076 and FF receiver-only
  diffuse 0.227, so the functional receiver is the larger diffuse term on the floor.
- SS receiver-only on BEAMD lobes reaches about 1e4. Those lobe targets are about 1e-9 and C0 does not qualify them;
  they are not gated.
- Parameters: senders 18,440 for SS / SF / FS / FF, 38,658 for rank 16, 225,858 for rank 256; receivers 448
  (scalar) and 39,943 (functional).
- Peak PyTorch memory per run: at most 3.43 GB.
- Below-horizon row-0 stencil share on the sender side: 0.76 % (N5) and 0.63 % (N7); 0 on the E2 panels.
- The e2e intermediates are not physically calibrated: sender-only about 1.0 and receiver-only from 0.8 to 165. Only
  their composed errors are comparable.

**Observations.**
- On BEAM held_member the learned FF chain is below the direction-only scalar floor by a factor of 2.9–3.3 on
  every directional kind, with both seeds. It is also below the C0 functional linear witness
  (0.437 / 0.549 / 0.455). On held_bin (native bins never trained on) FF is 0.13–0.18 against SS 0.50–0.59.
- On BEAM, neither input information alone (FS) nor output capacity alone (SF) recovers direction: SF equals SS and
  FS reaches 0.60–0.64. FF needs both.
- On SSS_N5 the gain comes with the functional output and receiver: SF is close to FF, and FS equals SS.
- On LIGHT, SF removes most of the SS lobe error (0.10–0.12 against 0.26–0.45) and FF reaches 0.03–0.04. FS equals
  SS composed. Its sender-only error is low (0.03–0.08), but the scalar receiver caps it (receiver-only 0.43).
- On these workloads the rank-16 and rank-256 angular operators do not beat the full operator on BEAM held_member
  directional kinds (0.24–0.40 against 0.18–0.20). They match it on LIGHT lobes and SSS_N5.
- e2e training on targets alone is worse than modular supervision in diffuse for both arms (0.55–0.98 against
  0.11–0.40), and worse for FF on every directional entry.
- SS e2e is better than SS modular on LIGHT lobes (0.11–0.30 against 0.26–0.45) and mixed on BEAM.
- Distance of FF composed errors from the half-to-half precision: at most 0.006 on LIGHT lobes, 0.012–0.021 on
  SSS_N5 and 0.013–0.029 on SSS_N7.

**Interpretation (scoped).** On the C0-qualified workload, with the frozen recipe, the learned functional chain
(alpha -> learned sender -> qualified coupling -> learned receiver) recovers within-bin direction information that the
scalar chain cannot represent. It is non-inferior to the scalar chain on the real families, and better on each of
them, on held configurations with both seeds. SYNTH is the exception: the training of both arms collapsed. The
sender was fitted partly in the action space of the same 16 receivers (exact half-A functionals in the training
loss), so C1 does not measure transfer to other receivers or to rendering. Stage D and Stage E address those.

**Unresolved.**
- Why the SYN sender collapses (initial output scale vs target for the synthetic family) was not isolated.
- Whether a stabilised recipe learns SYNTH was not measured.

## 2026-12-13 KST · Stage D / E design, development and pre-freeze review

Stage D and Stage E (`experiments/ecro_dft126d/render126d.py`; protocol sections `stageD` and `stageE`, appended by
dated amendment before any Stage D / E evidence) render the frozen C1 chain through the actual ECRO readout.

**Estimand.** ECRO HIGH at a pixel is thr(x1) · B[patch(x2), bin(x2 → x1)], where B is the outgoing radiance of x2
made of two or more scattering events. It is split as

    B = REST + COH + TAIL

- COH is the single-flight Event-3 part of B at the cohort's 16 Lambert receivers, carried by light leaving the
  cohort's sender patches. This is the C1 chain's estimand.
- REST is the native Event-3 of every other (sender, receiver) pair. By linearity it equals
  B3(b) − B3(b restricted to the cohort senders, at the cohort receivers) exactly.
- TAIL is the native Q/P global tail.

Every arm differs only in COH. LOW (e1, e2), camera paths, REST and TAIL are shared within one paired readout pass
per draw and native seed. Event ownership is unchanged: REST + native COH + TAIL reproduces the historical native
image, which is a contract against WL125B arm A.

**Readouts.** For a Lambert receiver the outgoing radiance does not depend on direction, so a chain's COH rows are
its four bilinear diffuse probes.
- Patch readout (primary): one value per receiver patch, the sum of the four probes, used for every bin and
  subcell.
- Sub readout (secondary): 4 × 4 subcell averages of the L2 bilinear reconstruction.
- The physical oracle rows come from the dense-bank incident hit values of two independent halves. Half B is the
  reference and half A gives its precision. The subcell oracle bins those hits by subcell.

**Arms.**
- D0: the native ECRO cohort flight, seeds 1 and 2. For SSS views D0 has three forms: CAR historical, coarse per
  bin, and the a_sub subcell table.
- D1_SS: the scalar chain on dense coupling.
- D2_FF_r16 and D2_FF_r256: the rank-constrained functional chains, seed 1268101, E2P and N5 only. No N7 checkpoint
  exists.
- D3_FF: the functional chain on dense coupling.
- D4_FF_native and D4_SS_native: diagnostic. The same senders and receivers run on the native relation rays (8 per
  receiver address, the native ray budget) instead of the dense banks.
- Oracles, for attribution only:
  - OPB and OPA: physical halves B and A.
  - OPB_bin: physical hits binned by subcell.
  - OPB_sub: bilinear reconstruction of the physical probes.
  - Physical incident read by the learned receiver.
  - Learned sender read by the exact functionals.

**Views.**

| View | Stage | Light | References |
|---|---|---|---|
| E2_T0_fix | D | WL125B fixture | WL125B ER files (camera path tracer of the same draw; HIGH = camera events 3..6, Event-3 = exactly 3) |
| E2_T0_L119 | D | C0 LIGHT configuration 119 (C1 held) | rendered here with the WL125B estimator |
| N5_W0, N5_W2, N7_W0 | D | view light | D115 streams (two independent draws); N5_W0 also WL124 physical Event-3 |
| E2_T1_fix | E | WL125B fixture | WL125B ER files |
| E2_T1_L119 | E | configuration 119 | rendered here |

Render settings:
- E2: 256², 1024 spp, draws 869201 and 869753.
- SSS: 512², 4096 spp, the registry seeds.
- Arm composites use native seed 1. Native seed 2 renders the native components only, for the D0 spread.

**Coverage, measured before the freeze, arm-blind.** These development scripts ran only native and physical
quantities at the fixture views:

| View | Physical cohort share of HIGH (frame) | Max per pixel | Pixels ≥ 0.5 % / 1 % / 5 % of HIGH | Component precision (OPA vs OPB image) |
|---|---|---|---|---|
| E2_T0 fixture | 2.2e-4 | 0.5 % | – / – / 0 | 0.014 |
| E2_T0 configuration 119 | 5.4e-4 | – | – / – / 1–2 | 0.020 |
| N5_W0 | 3.8e-4 | 2.2 % | 3,933 / 211 / 0 | 0.0032 |
| N5_W2 | 5.9e-4 | 1.8 % | 2,887 / 373 / 0 | 0.0037 |
| N7_W0 | 2.9e-4 | 1.2 % | 2,272 / 85 / 0 | 0.0023 |
| E2_T1 fixture | 1.3e-3 | – | – / – / 268 | – |

- The SSS HIGH reference precision on the frame is 2.1–2.3 %.
- The learned chain exists only for each cohort's 16 receivers, so at these views its effect on the frame is far
  below the reference precision.
- Stage D therefore measures the learned HIGH primarily as the rendered cohort component through the actual
  readout, paired with the physical oracle under the same camera paths.
- HIGH, Event-3 and complete-frame errors against the independent references are reported. A predeclared
  resolvability rule (G_D_frame) states when the frame can separate the arms at all.
- The chain is not extended to other receivers or senders. That would mean untrained transfer and an
  event-ownership change.

Other arm-blind facts:
- Native ECRO cohort flight against the physical oracle (component image): 0.52 (N5_W2) and 0.62 (N7_W0).
- E2_T0 fixture: the physical cohort rows sum to 0.209 against 0.033 for the native rows.

**Gates and decisions (frozen).**
- Qualification: a view qualifies if its contracts pass and its component precision is ≤ 0.10.
- G_D_component (patch readout against OPB_patch, per seed): ADVANTAGE if FF ≤ 0.9 × SS; REGRESSION if
  FF > SS + 0.03; NON_INFERIOR otherwise. Statuses combine across seeds as in C1.
- G_D_spatial: the same classification applied to the sub readout against the physical 4 × 4 subcell oracle
  OPB_bin. A view is NOT_QUALIFIED for this gate if its binned precision exceeds 0.10.
- G_D_frame:
  - NOT_RESOLVED if the cohort ROI (OPB ≥ 5 % of the HIGH reference in both draws) has fewer than 100 pixels, or if
    the matched frame impact of SS and FF differs by less than the HIGH reference precision on that ROI.
  - Otherwise SURVIVES or CONTRADICTED, from the HIGH errors against the reference.
- Stage D precedence: IMPLEMENTATION_DEFECT > WORKLOAD_UNQUALIFIED > NUMERICAL_LIMIT > RENDERED_REGRESSION
  (REGRESSION in the component or spatial gate, or CONTRADICTED) > INCONCLUSIVE > MIXED_RENDERED_NON_INFERIOR >
  PASS_RENDERED_H2_ADVANTAGE (every qualified view ADVANTAGE in the component gate).
- Stage E: frozen parameters and receiver node measure. Only the permitted geometry-dependent state is rebuilt:
  dense banks with the T0 seeds, coupling, native relation rays, sender spatial nodes, sources, native state and
  physical oracle.
- The stale control reuses the paired T0 chain output unchanged.
- G_E_retention, per seed: RETAINED if FF's moved-class patch table error at T1 is ≤ its T0 value + 0.05 and its
  component image error is ≤ its T0 value + 0.05. DEGRADED if both exceed that margin.
- Stage E precedence: … > REUSE_DEGRADED > INCONCLUSIVE > PASS_FROZEN_EDIT_REUSE.
- Economics are measured at E2_T0_fix and N5_W0 as busy time under the duty cap on a shared GPU. These are
  contended indications, labelled as such. Intrinsic mechanism cost (encoding, sender, receiver, projection) is
  separated from the experimental dense-coupling cost (bank trace, coupling build, couple).

**Contracts verified in development** (arm-blind at the fixture views; learned arms only on C0 train
configurations):
- Dense coupling equals the C1 group coupling exactly (E2, N5, N7).
- Native relation-bank hit agreement is 1.0. Native hits: 196 (E2), 899 (N5), 1,085 (N7); dense hits: 182,665,
  –, 531,483.
- Source regeneration ≤ 1.9e-6; physical regeneration 0.
- Chain equals the C1 group path to ≤ 1.3e-7.
- LOW pairing ≤ 1.5e-9 against WL125B. D0 against WL125B arm A ≤ 1.6e-8 (E2_T0, E2_T1, N5_W0, N5_W2, N7_W0).
- Composition closure ≤ 3.1e-8.
- Held-light LOW pairing against the in-run camera path tracer: 7.8e-9.
- E2_T1 edit cohort: bank sample coordinates and receiver node measure equal to T0; sender nodes unchanged (the
  panel is static); dense hits 182,665 → 434,623.

Train-configuration table errors (patch readout, development only):

| Cohort | SS | FF | FF_r16 | FF_r256 | D4 (native relation rays) |
|---|---|---|---|---|---|
| E2 LIGHT | 0.40–0.44 | 0.077–0.085 | 0.30 | 0.12 | 0.53–0.62 |
| N5 | 0.048–0.052 | 0.021–0.022 | 0.024 | 0.022 | 0.29–0.31 |
| N7 | 0.216–0.220 | 0.044–0.046 | – | – | 0.13–0.27 |

**Development changes before the freeze.**
- The coupling-equality check compared CSR matrices through dense copies. N7's 0.5 GB P1 overflowed the 0.4 memory
  cap, so the check now compares CSR components exactly.
- No E2 held LIGHT configuration gives a visible cohort ROI. Configuration 119 was kept as the C1-held view, chosen
  by an arm-blind ROI score.
- The 5 % ROI rule and the resolvability clause were written after the coverage table above, which is arm-blind.
- The full driver ran in development mode (`results/dft126d/dev_D`): every view's light replaced by C0 train
  configuration 3, 64 spp (E2) and 256 spp (SSS), E2 references rendered here, SSS D115 streams of the fixture light
  (light-mismatched). Exit 0. Every contract held (≤ 8.4e-8) except the SSS LOW against the D115 streams, which
  fails by construction under the light substitution. Peak torch memory per view was ≤ 3.9 GB.
  - On the moved receivers of E2_T1, at the train configuration, the physical subcell oracle differs from its patch
    mean by 0.54.
  - The FF sub readout followed this structure (0.13 against OPB_bin; SS sub 0.56).
  - This development observation, on a train configuration, led to G_D_spatial being added as a gate before the
    freeze. It had been a reported-only line.
- Development figures (train configuration only, not evidence):
  - FF component 0.012–0.074 against SS 0.037–0.42.
  - Stage E retention held for both seeds. The stale control was 0.84 against 0.053 for the rebuilt chain.

### Pre-freeze review

An independent read-only review subagent checked the driver against the protocol sections, the C1 / C0 code, the
pt86, tracer115 and masks86 readouts, the WL125B reference production and the development outputs. It found no
defect that would misapply the decision when every value is finite and every contract passes. It confirmed:
- the gate thresholds, seed pairing, status combination and precedence;
- the reference pairing: WL125B `er/1/{geometry}_{i}` corresponds to draws 869201 and 869753; the D115 streams
  and WL124 physical Event-3 correspond to the registry seeds;
- the readout indexing;
- the edit cohort identity and the stale control.

| Finding | Disposition |
|---|---|
| A non-finite arm value made the view JSON write raise, so NON_FINITE / NUMERICAL_LIMIT could not be reached (blocking) | Views and decisions are written with NaN / Infinity literals. The finiteness test treats null as non-finite. Protocol `metrics.non_finite` |
| A view with an all-zero physical component would pass as ADVANTAGE (0 ≤ 0.9 × 0) | A view qualifies only with a non-zero OPB component (`component_signal`) |
| The per-view `qualified` flag ignored contracts (the outcome was unaffected) | `qualified` now requires the view's contracts too |
| E2 had no native-source contract | Added the WL125B render_er check of the native scalar source against `ctx.source` |
| Economics: render cost included JIT compilation (adding one table appeared cheaper); dense bank trace not timed | One warm-up launch excluded and the mean of 8 launches taken; cohort construction (dense banks + sender queries) timed |
| Throttle: no error handling on the control file, duty not clamped, primary did not require the cap | Partly written file keeps the previous setting; duty clamped to [0.05, 1]; primary refuses to start without the control file |
| In-run references and masks not hashed; table / mask writes not atomic | Hashed into `reference_files`; atomic writes |
| `zip` could truncate the bank equality check | Bank counts compared first |
| Matched impact of sub readouts used OPB_patch | Readout-matched (OPB_bin for sub) |
| WL125B / D115 reference contracts never ran through this driver in development | `--dev-arm-blind` runs the fixture views at full samples with native and physical tables only |
| Stage E: WORKLOAD_UNQUALIFIED / NUMERICAL_LIMIT undefined; pair qualification; T0 / T1 component support differs | Defined; a Stage E view also needs its E2_T0 pair qualified; support difference stated in `stageE.gates.support_note` |
| Physical seed family 1268801 near the C0 SSS seeds | Base moved to 21268801 |
| G_D_frame is expected to be NOT_RESOLVED on the Stage D views | Stated in the gate text: CONTRADICTED can arise only where an ROI exists (E2_T1) |
| D0 seed spread was not a statistic | `native_seed_spread_high` per mask |

Disclosed (review finding 11): development ran the learned arms on the edited E2_T1 geometry at C0 train
configuration 3. At that train configuration the chain retained its error after the rebuild (FF component 0.053 /
0.059 against SS 0.175 / 0.178; stale 0.84), so the direction of the Stage E result at the frozen lights was
foreseeable. G_D_spatial was added after these development numbers. No held configuration and no fixture light was
evaluated with learned arms.

### Development runs with the reviewed driver

Both runs used the reviewed driver under the owner's GPU cap (duty 0.5, torch memory fraction 0.4).

**Arm-blind run** (`results/dft126d/dev_D_armblind`, exit 0). Every view ran at its frozen light and full sample
count, with native and physical tables only and no learned arm.

| View | LOW pairing | D0 vs WL125B arm A | LOW vs D115 streams | Native source | Closure | Component precision patch / bin | ROI pixels | HIGH reference precision (frame) | Native seed spread (frame) |
|---|---|---|---|---|---|---|---|---|---|
| E2_T0_fix | 8.0e-9 | 1.1e-8 | – | 3.2e-8 | 2.3e-8 | 0.014 / 0.042 | 0 | 0.075 | 0.007 |
| E2_T0_L119 | 7.6e-9 | – | – | 3.1e-8 | 2.3e-8 | 0.020 / 0.049 | 0 | 0.076 | 0.005 |
| E2_T1_fix | 8.0e-9 | 1.6e-8 | – | 3.3e-8 | 2.2e-8 | 0.014 / 0.025 | 242 | 0.075 | 0.007 |
| E2_T1_L119 | 7.7e-9 | – | – | 3.2e-8 | 2.2e-8 | 0.019 / 0.030 | 203 | 0.076 | 0.005 |
| N5_W0 | 1.4e-9 | 9.0e-9 | 1.1e-8 | 3.5e-8 | 2.7e-8 | 0.003 / 0.004 | 0 | 0.020 | 0.002 |
| N5_W2 | 1.4e-9 | 1.0e-8 | 1.1e-8 | 3.4e-8 | 3.2e-8 | 0.003 / 0.006 | 0 | 0.023 | 0.002 |
| N7_W0 | 1.6e-9 | 1.1e-8 | 1.2e-8 | 3.4e-8 | 2.8e-8 | 0.002 / 0.004 | 0 | 0.021 | 0.004 |

Reading the table:
- LOW pairing for E2 is against the camera path tracer of the same draw; for SSS it is against the WL125B files.
- Every WL125B and D115 reference contract holds, which the earlier development runs could not test.
- Every view qualifies on precision.
- The Stage D views have no cohort ROI, so G_D_frame is NOT_RESOLVED there by construction.

**Learned-arm development run** (`results/dft126d/dev_D2`, exit 0). Every light was replaced by C0 train
configuration 3, at 64 spp for E2 and 256 spp for SSS.
- The run's development decision reads IMPLEMENTATION_DEFECT for both stages. The only failing contract is the SSS
  LOW against the D115 streams on N5_W0, N5_W2 and N7_W0. It fails by construction: those streams belong to the
  frozen view light, and development substitutes the train configuration. The arm-blind run above passes it at the
  frozen light.
- Every other contract passed.
- At the train configuration (development only, not evidence):
  - G_D_component was ADVANTAGE on every view.
  - G_D_spatial was ADVANTAGE on E2 and not qualified on SSS, because the SSS binned precision at 256 spp exceeds
    0.10.
  - Stage E was RETAINED for both seeds: FF 0.053 / 0.059 against stale 0.84.
- Peak torch memory per view was ≤ 3.9 GB.

**Readout launch costs** (contended, under the cap):

| Workload | Launch | 3 native tables | Plus 1 learned table |
|---|---|---|---|
| E2 | 16 spp, 256² | 72.0 ms | 71.5 ms |
| N5 | 64 spp, 512² | 132.4 ms | 134.9 ms |

**Reviewer package.** `package126d.py` was run on the `dev_D2` output into the session scratch directory, not into
`evaluation/126D`. The output is 37 figures and a 40-page PDF, one figure per page with its caption. Changes after
viewing it:
- Titles wrapped.
- The rank-constrained arms D2_FF_r16 and D2_FF_r256 added to the component dot plots, as hollow FF-coloured
  markers.
- The stale control re-encoded as an FF marker; it had used the native colour.
- Economics bars grouped into intrinsic mechanism, native ECRO, experimental dense-coupling apparatus and readout
  launch.
- The orphan "Figures" heading hidden in print.

**Protocol text clarification before the freeze.** The G_D_frame text now states that E2_T1 frame statuses are a
descriptive Stage E line and do not enter the Stage D outcome. `decide()` already used Stage D views only, so no code
changed.

**Dependency check.** Every repository module the driver and the package builder import is tracked, except
`experiments/ecro_dft126c/incident126c.py`. That file is untracked, belongs to another session and is imported
read-only. Its sha256 is `55fb511f…`, equal to the value recorded in the protocol's dependency table.
