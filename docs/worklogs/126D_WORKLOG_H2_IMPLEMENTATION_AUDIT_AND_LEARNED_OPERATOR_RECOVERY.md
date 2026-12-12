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

## 2026-12-13 KST · Stages D and E result

**Execution.**
- Freeze commit `735c6a2e`. The primary `render126d.py results/dft126d/stageD --control results/dft126d/stageD.control.json`
  was launched detached through `results/dft126d/stageD.sh`. The launcher verified that `experiments/ecro_dft126d` equals
  the freeze and that the `incident126c.py` hash matches.
- Local RTX 5080 under the owner's cap (duty 0.5, PyTorch memory fraction 0.4) from 01:30:38 to 01:44:19 KST, exit 0.
- `decision_stageDE.json` sha256 `465fe979…`, `run_identity.json` `c8beec6c…`.
- Peak PyTorch memory per view was at most 3.86 GB. No arm value was non-finite.

**Frozen decisions.**
- Stage D: **PASS_RENDERED_H2_ADVANTAGE**. Every qualified Stage D view (5 of 5) is ADVANTAGE in G_D_component and in
  G_D_spatial, with both seeds. G_D_frame is NOT_RESOLVED on every view, as predeclared.
- Stage E: **PASS_FROZEN_EDIT_REUSE**. Both edit views are qualified and RETAINED with both seeds.
- No contract failed.

**Contracts** (primary, every view):
- Dense coupling equals the C1 group coupling in every field. Native relation-bank hit agreement is 1.0.
- Binned subcell mean equals the patch value to ≤ 1.4e-7.
- LOW pairing ≤ 8.1e-9 against the in-run camera path tracer and ≤ 1.7e-9 against WL125B. SSS LOW against the D115
  streams ≤ 1.2e-8.
- D0 against WL125B arm A ≤ 1.4e-8.
- Composition closure ≤ 3.2e-8. Native source ≤ 3.6e-8.
- Stage E bank sample coordinates and receiver node measure equal T0.

### Measurement

Rendered cohort component, patch readout (relative L1 against the physical half-B oracle; mean of two draws; seeds
1268101 / 1268102):

| View | Precision (A vs B) | Native ECRO | SS | FF | FF_r16 | FF_r256 | D4 FF (native rays) | D4 SS (native rays) |
|---|---|---|---|---|---|---|---|---|
| E2_T0 fixture | 0.014 | 0.838 | 0.197 / 0.190 | 0.080 / 0.100 | 0.093 | 0.050 | 0.406 / 0.387 | 0.514 / 0.495 |
| E2_T0 light 119 | 0.020 | 0.778 | 0.410 / 0.404 | 0.038 / 0.042 | 0.064 | 0.026 | 0.412 / 0.392 | 0.443 / 0.445 |
| N5_W0 | 0.003 | 0.436 | 0.029 / 0.030 | 0.007 / 0.008 | 0.014 | 0.012 | 0.129 / 0.133 | 0.136 / 0.139 |
| N5_W2 | 0.003 | 0.525 | 0.039 / 0.043 | 0.012 / 0.013 | 0.020 | 0.017 | 0.160 / 0.166 | 0.147 / 0.152 |
| N7_W0 | 0.002 | 0.610 | 0.091 / 0.089 | 0.038 / 0.039 | – | – | 0.067 / 0.069 | 0.159 / 0.154 |
| E2_T1 fixture (E) | 0.014 | 0.847 | 0.064 / 0.063 | 0.059 / 0.067 | 0.043 | 0.024 | 0.374 / 0.385 | 0.518 / 0.530 |
| E2_T1 light 119 (E) | 0.019 | 0.673 | 0.384 / 0.396 | 0.066 / 0.067 | 0.097 | 0.059 | 0.381 / 0.371 | 0.364 / 0.362 |

Rank arms have one seed, and N7 has no rank checkpoint.

Attribution oracles, patch readout:

| View | physical incident → SS receiver | physical incident → FF receiver | SS sender → exact functionals | FF sender → exact functionals |
|---|---|---|---|---|
| E2_T0 fixture | 0.013 | 0.014 | 0.197 / 0.189 | 0.079 / 0.100 |
| E2_T0 light 119 | 0.022 | 0.021 | 0.411 / 0.404 | 0.038 / 0.041 |
| N5_W0 | 0.010 | 0.003 | 0.018 / 0.015 | 0.007 / 0.008 |
| N5_W2 | 0.015 | 0.003 | 0.020 / 0.018 | 0.012 / 0.013 |
| N7_W0 | 0.007 | 0.005 | 0.082 / 0.081 | 0.038 / 0.039 |
| E2_T1 fixture | 0.034 | 0.016 | 0.092 / 0.091 | 0.069 / 0.078 |
| E2_T1 light 119 | 0.287 | 0.024 | 0.281 / 0.276 | 0.068 / 0.071 |

Subcell readout against the physical hits binned by 4 × 4 subcell:

| View | Binned precision | Physical patch mean (no within-patch structure) | Bilinear of physical probes | SS | FF | FF_r16 | FF_r256 | Native ECRO (SSS, coarse per bin) |
|---|---|---|---|---|---|---|---|---|
| E2_T0 fixture | 0.042 | 0.086 | 0.037 | 0.215 / 0.210 | 0.089 / 0.107 | 0.098 | 0.069 | – |
| E2_T0 light 119 | 0.049 | 0.102 | 0.030 | 0.416 / 0.410 | 0.069 / 0.070 | 0.080 | 0.048 | – |
| N5_W0 | 0.004 | 0.043 | 0.008 | 0.036 / 0.036 | 0.012 / 0.012 | 0.017 | 0.015 | 0.430 |
| N5_W2 | 0.006 | 0.068 | 0.018 | 0.052 / 0.056 | 0.025 / 0.025 | 0.029 | 0.027 | 0.518 |
| N7_W0 | 0.004 | 0.071 | 0.030 | 0.104 / 0.104 | 0.053 / 0.054 | – | – | 0.611 |
| E2_T1 fixture | 0.025 | 0.140 | 0.097 | 0.251 / 0.251 | 0.126 / 0.130 | 0.131 | 0.107 | – |
| E2_T1 light 119 | 0.030 | 0.312 | 0.044 | 0.567 / 0.577 | 0.102 / 0.105 | 0.128 | 0.096 | – |

The physical patch-mean column was computed after the run from the stored component images. The view JSON has no
such entry; see the package note below.

Frame level, with native seed 1 composites:
- The arms change the frame-level HIGH by the matched impact Σ|C − C_phys| / Σ HIGH:
  - FF: 2.6e-6–2.1e-5;
  - SS: 1.1e-5–2.0e-4;
  - native ECRO: 2e-4–4e-4.
- These are against a HIGH reference precision on the frame of 0.075–0.076 (E2) and 0.020–0.023 (SSS).
- The HIGH frame error is therefore identical to three decimals in every arm: 0.053 / 0.053 (E2_T0), 0.014 (N5_W0),
  0.016 (N5_W2), 0.015 (N7_W0).
- Complete-frame errors are 0.013 (E2) and 0.004–0.006 (SSS), equal across arms.
- The native seed spread of HIGH on the frame is 0.002–0.007.
- Every per-mask HIGH, Event-3 and complete-frame value for every arm, including the near-contact, flank, disk,
  silhouette and contact-shadow masks, is in the view JSON.
  - Arms differ there by at most 0.001.
  - Example: N7_W0 near-contact HIGH is 0.036 for every arm, against a reference precision of 0.031. The residual
    there is in the shared native rest and tail.

Cohort ROI (pixels where the physical cohort component is ≥ 5 % of the HIGH reference in both draws): it exists only
after the edit, with 242 pixels (E2_T1 fixture) and 203 (E2_T1 light 119). The cohort share of HIGH in the ROI is
8.8 % / 7.0 %.

| E2_T1 ROI | Native ECRO | SS | FF (two seeds) | HIGH reference precision |
|---|---|---|---|---|
| Matched impact, fixture | 0.081 | 0.0036 / 0.0034 | 0.0041 / 0.0046 | 0.134 |
| HIGH error, fixture | 0.137 | 0.100 / 0.100 | 0.099 / 0.098 | 0.134 |
| HIGH signed bias, fixture | −0.121 | −0.043 | −0.037 | |
| Event-3 error, fixture | 0.365 | | 0.238 | not measured |
| Matched impact, light 119 | 0.049 | 0.020 / 0.020 | 0.0050 / 0.0048 | 0.146 |
| HIGH error, light 119 | 0.158 | 0.138 / 0.137 | 0.126 / 0.126 | 0.146 |
| HIGH signed bias, light 119 | −0.136 | −0.096 | −0.082 | |
| Event-3 error, light 119 | 0.369 | | 0.290 | not measured |

By the frozen rule both E2_T1 views are NOT_RESOLVED for G_D_frame, a descriptive Stage E line: |I_SS − I_FF| is
below the ROI reference precision.

Stage E, frozen weights, box-B edit. Moved class: the 14 cohort receivers on box B. Stationary class: 2 receivers.

| View | Seed | FF moved-class table T0 → T1 | FF component T0 → T1 | Retention | Stale FF component | SS component at T1 |
|---|---|---|---|---|---|---|
| fixture | 1268101 | 0.086 → 0.065 | 0.080 → 0.059 | RETAINED | 0.772 | 0.064 |
| fixture | 1268102 | 0.104 → 0.074 | 0.100 → 0.067 | RETAINED | 0.768 | 0.063 |
| light 119 | 1268101 | 0.102 → 0.128 | 0.038 → 0.066 | RETAINED | 0.663 | 0.384 |
| light 119 | 1268102 | 0.113 → 0.127 | 0.042 → 0.067 | RETAINED | 0.659 | 0.396 |

- G_D_component at T1 (descriptive): NON_INFERIOR on the fixture light (FF 0.059 / 0.067 against SS 0.064 / 0.063) and
  ADVANTAGE on light 119.
- Moved-class physical precision: 0.020 / 0.029.
- The stationary class carries a physical cohort signal of 1.7e-4 and 3.5e-4. The moved class carries 0.88 and 1.19.
  Its relative errors (SS 1.7–2.1, FF 0.12–0.38, stale FF 0.20–0.48) are ill-conditioned and are not interpreted.

**Economics.** Busy time is the median of three runs on the shared GPU under the duty cap: contended indications.
Scope: the cohort chain covers the 16 receivers and the cohort senders (10 sender patches on E2, 32 on N5); the native
evaluation covers the whole scene.

| Item | E2_T0 fixture | N5_W0 |
|---|---|---|
| Functional source encoding (alpha and s) | 5.2 ms | 6.1 ms |
| Sender FF / SS / FF_r16 / FF_r256 | 9.7 / 0.86 / 1.07 / 1.38 ms | 9.0 / 0.62 / 1.47 / 1.50 ms |
| Projection FF / SS | 1.84 / 0.17 ms | 1.53 / 0.22 ms |
| Receiver FF / SS | 0.43 / 0.29 ms | 0.46 / 0.26 ms |
| Intrinsic FF chain (encode + sender + projection + receiver) | about 17 ms | about 17 ms |
| Native ECRO whole-scene evaluation | 1.13 ms | 0.95 ms |
| Experimental apparatus: dense coupling application FF | 0.31 ms | 0.70 ms |
| Experimental apparatus: dense coupling build | 137 ms | 146 ms |
| Experimental apparatus: cohort dense banks + sender queries | 5.1 s | 3.9 s |
| Readout launch: LOW only / 3 native tables / + 1 learned table | 49.8 / 63.4 / 65.5 ms (16 spp, 256²) | 101.0 / 116.6 / 115.5 ms (64 spp, 512²) |
| Functional source state alpha / scalar s | 3.39 MB / 7.7 KB | 10.8 MB / 24.6 KB |
| Dense coupling Qh + Pm + P1 / native | 77.4 MB / 3.70 MB | 179.6 MB / 3.98 MB |
| Dense / native hits | 182,665 / 196 | 435,571 / 899 |

- Parameters: sender 18,440 (rank 16: 38,658; rank 256: 225,858); functional receiver 39,943; scalar receiver 448.
- Receiver output: 21 functionals per receiver, 84 bytes. The rendered cohort subcell table is 196,608 bytes; the
  native full table is 975,360 bytes.

### Observation

- **The rendered component follows the C1 ordering.** In the actual camera readout the FF cohort component is closer
  to the physical oracle than the SS component on every Stage D view, with both seeds, by a factor of 1.9–10.7 (SS / FF). Native
  ECRO's cohort flight is 0.44–0.85 on every view.
- **Where the chain's error sits.**
  - The learned functional receiver, given the physical incident, is within 0.003–0.024 of the oracle: at or near the
    oracle's precision.
  - The FF sender read by the exact functionals reproduces the composed FF error to within 0.0005 on the Stage D views
    and within 0.011 after the edit.
  - The rendered residual is therefore the learned sender's.
  - The scalar receiver given the physical incident is also near precision before the edit, but it reaches 0.287 on
    E2_T1 light 119. There the moved receivers see an incident distribution that its per-bin densities do not
    represent; the FF receiver gives 0.024.
- **Within-patch structure.**
  - On six of seven views the FF subcell readout is below the physical patch-mean floor. The largest margin is on
    E2_T1 light 119: 0.102 against 0.312.
  - On E2_T0 fixture it is not: 0.089 / 0.107 against 0.086. The FF subcell readout there shows no within-patch
    structure beyond a correct patch mean.
  - SS subcell readouts are above the floor on every view.
- **Rank-constrained operators.**
  - In rendering, on the E2 cohort, FF_r256 (one seed) is below FF on every E2 view: 0.050 against 0.080 / 0.100, and
    0.024 against 0.059 / 0.067. FF_r16 is mixed.
  - On N5 FF is below both rank arms.
  - In C1 (BEAM held_member) FF was below both rank arms on every directional kind.
- **Native relation rays (D4).**
  - With the same learned sender and receivers on the native eight relation rays, FF is 0.07–0.41 and SS 0.14–0.53.
  - E2 and N5 carry about 0.4 and 0.13–0.17 of error. N7 keeps a partial FF advantage (0.067 against SS-native 0.16).
- **Edit.**
  - After the box-B edit the rebuilt chain keeps its error level on the moved receivers. On the fixture light it
    improves.
  - Reusing the before-edit output (stale) gives 0.66–0.77.
  - On the fixture light the T1 SS component (0.063) is as close as FF; on light 119 SS is 0.38–0.40.
- **Visual** (reviewer package).
  - In the component crops the FF cohort component reproduces the physical within-patch gradients on the moved
    box-B face (E2_T1) and on the N5 / N7 sphere near the contact. Native ECRO's cohort flight is visibly dimmer and
    smoother.
  - The FF error map on E2_T1 light 119 is concentrated on the lit box-B face.
  - In the full HIGH frames, crops and near-contact regions the arms cannot be told apart. Every HIGH error map is
    dominated by the reference noise and by the shared native rest and tail. On N7 this includes a streak along the
    sphere–floor contact line in every arm.
  - No stair-step, halo or discontinuity specific to a learned arm is visible at frame level. At component level the
    cohort's patch-support boundary is visible equally in the physical oracle and the learned arms.

### Interpretation (scoped)

- Under dense coupling and the C0-qualified workload, the learned functional chain's advantage over the scalar chain
  and native ECRO survives the actual ECRO camera readout as a rendered component on all five Stage D views. It also
  survives a frozen-weight geometry edit on the moved receivers.
- At frame level the comparison cannot resolve the arms. The chain replaces a single-flight component that is
  0.02–0.13 % of HIGH on these views, and at most about 9 % in the 200–240 post-edit ROI pixels. The arms' frame-level
  differences are 3e-4 to 3e-3 of the HIGH reference precision. NOT_RESOLVED is a coverage and
  precision property of this experiment, not evidence for or against a frame-level effect.
- The binding learned term is the sender. The functional receiver is near oracle precision.
- The rendered advantage is conditional on dense coupling. With the native relation rays most of it is lost on E2 and
  N5. This is consistent with WL126's native-composition finding, which is outside the H2 scope here.
- Rank-256 is not worse than the full operator in rendering on E2 (one seed). The full operator's advantage over the
  rank-constrained arms is therefore not established in rendering.

**Disclosures.**
- `package126d.py` was changed after the freeze, before it was run on the primary output. It is presentation only;
  the evidence computation and the decision are unaffected.
  - The physical patch-mean floor of the subcell plot had pointed at a non-existent JSON key and was not drawn. It is
    now computed from the stored images.
  - A legend label and the caption of that plot were edited.
  - Both changes are in the result commit.
- The rank arms were run with one seed (C1 trained them with one seed).

## 2026-12-13 KST · Final report

This section closes WL126D. It summarises the evidence of the sections above, which hold the full tables, and gives
the scoped verdicts the brief requires. Labels:
- **Measured**: a frozen primary run of this batch.
- **Development**: train-internal or train-configuration runs; not evidence.
- **Historical**: WL126 / WL126B / WL126C records, unchanged.

### Implementation Fact

**What WL126B / WL126C implemented** (Stage 0 audit, this worklog).
- WL126B tested a 256-coefficient incident candidate (4 × 4 spatial hats × real SH degree 3) against scalar64 and
  incident16.
  - Its synthetic "scalar64" arm one-hot encoded only four cosine rings.
  - Its learned "rank16" was a full 64 × 64 linear map.
  - Its real-basis "pointwise L1" averaged in-sample fits of two banks with different ray coordinates. It was not a
    held reconstruction error.
- WL126C kept the native parent patches, the 64 bins, the eight relation rays and the native LOW / Q/P tail.
  - Stage B' measured the bin-local positive `A4_local441` incident representation, 3 × 3 spatial × 7 × 7 angular
    hats per native bin. It used a non-linear projected-gradient positive fit, one 128-ray bank per address and a
    cos²-weighted "diffuse" probe. Its synthetic action gate was a copy of the field gate.
  - Its "P3_incident256" arm was the 324-coefficient 3 × 3 × SH5 basis.
  - Stage C did not implement the H2 chain:
    - the "functional" sender received the 64 scalar bin means;
    - the source family removed the scalar information;
    - there was no geometry coupling, and the receiver was a non-linear SiLU MLP;
    - 7.27 M + 14.52 M parameters were trained on 96 samples for 200 steps;
    - the rank controls were unconstrained linear maps;
    - the code changed after the run, and the protocol was written after the evidence.

**Retained.** The following are retained:
- the native contracts (parent patches, 64 equal-solid-angle bins, eight relation rays per address, native LOW, native
  Q/P global tail, native ray budget);
- the WL125B 441 hat-moment functional source encoding;
- the `A4_local441` bin-local incident basis.

**Corrected** (Stage B'', Stage C0).
- Independent construction and evaluation halves, with a precision split that qualifies every estimand.
- A single-cosine diffuse measure.
- The P1 baseline fitted on half A.
- A **linear** normalised hat-moment projection P4L replaces the non-linear positive fit for the runtime state. The
  positive fit is kept as the diagnostic P4n.
- The synthetic action is computed.
- The P3* comparator is the stronger of the 256- and 324-coefficient arms.
- A qualified learned workload: exact native-scalar equality within groups (BEAM), with a direction-only scalar
  ambiguity floor.

**Replaced.** The WL126C Stage C learned trial is replaced by the C1 chain, and its unconstrained rank controls by
angular rank-l operators of the same sender family.

**The actual learned H2 chain** (Stage C1, executed unchanged in Stages D and E).

    alpha = FunctionalSourceEncoding(source)     WL125B: 7 × 7 spatial × 3 × 3 within-bin hat moments per (patch, bin)
    b     = LearnedFunctionalSender(alpha)       local441 outgoing coefficients per (patch, bin)
    e     = QualifiedGeometryCoupling(G, b)      b at the dense-bank hits (current geometry), then the P4L projection
    T     = LearnedFunctionalReceiver(e)         receiver functionals

- **Sender.** b = Σ_{r<2} S_r(x_o, x_i) A_r(ω_i, ω_o) applied to alpha.
  - S is an MLP over node-pair geometry.
  - A is exp(MLP) over direction-pair features, including two log-proximity features (mirror cosine, half-vector z).
  - The rank-constrained arms D2_FF_r16 / r256 replace A with a rank-l product of softplus factors.
  - The operator is linear in alpha and non-negative. It has 18,440 parameters (rank 16: 38,658; rank 256: 225,858).
- **Receiver.** T = albedo · Σ_n m_n g(node) e_n.
  - m_n is the geometric cosine-weighted bank quadrature measure.
  - g = exp(MLP) over in-bin coordinates, position and direction with sin / cos features: 39,943 parameters.
  - The scalar receiver is a free per-bin density with 448 parameters.
- **Scalar chain (SS).** The same sender family on patch-centre / bin-centre nodes, with the scalar receiver.
- **Training.** Modular supervision against the physical C0 sender queries, plus a family-balanced action loss. The
  exact half-A functionals of the same 16 receivers appear only in that loss.
- **Rendering integration (Stages D and E).**
  - The cohort's 16 receivers are Lambertian, so their outgoing radiance is the learned receiver's four bilinear
    diffuse probes.
  - The single-flight cohort component COH replaces the native cohort flight inside
    HIGH = thr(x1) · B[patch(x2), bin(x2 → x1)], with B = REST + COH + TAIL.
  - REST is the native Event-3 of every other (sender, receiver) pair (exact by linearity). TAIL is the native Q/P
    global tail.
  - Every arm shares LOW, REST, TAIL and the camera paths.
  - Native relation rays (D4) or dense banks (D1–D3) carry the coupling. Only the geometry-dependent state is rebuilt
    after an edit. No oracle output enters a learned arm.

### Measurement

| Question | Evidence (measured unless labelled) |
|---|---|
| Physical qualification | Stage B'' PASS after amendment A1: 53 / 53 gate instances with independent halves. The linear P4L incident projection reproduces directional receiver actions within 0.018–0.122 on N5 / N7 / E2_T0 / E2_T1. Scalar64 gives 0.13–2.0; the SH arms give 0.3–419 and have negative fractions of 0.07–0.27. The frozen A4 outgoing + P4L chain is within 0.022 of the physical-source actions. Pointwise incident field L1 stays at 0.66–1.20. |
| Learned workload qualification | Stage C0 QUALIFIED. On BEAM, members with exactly equal native scalar sources (deviation 1.2e-7) differ by 0.84–1.14 in pooled range from the within-bin direction alone. Their direction-only scalar floor is 0.49–0.62, 8–12 × the precision. SYNTHL control floor is exactly 0. LIGHT / SSS_N5 / SSS_N7 are precision-qualified; their linear functional witness does not beat the scalar witness. |
| Scalar ambiguity | BEAM direction-only floor (median, held_member) 0.632 / 0.529 / 0.652 (shifted / narrow / correlated). The learned SS chain is 0.769 / 0.842 / 0.765. |
| Learned sender | C1, BEAM held_member, seed 1268101: the learned FF sender read by the exact receiver functionals gives 0.222 / 0.196 / 0.181 / 0.200 (diffuse / shifted / narrow / correlated), against composed 0.223 / 0.194 / 0.180 / 0.198. Stage D: the FF sender read by the exact functionals gives 0.007–0.10 against the rendered oracle and accounts for the composed error (within 0.0005 at T0, within 0.011 after the edit). |
| Learned receiver | C1, BEAM held_member: physical sender with the learned functional receiver gives 0.032 / 0.055 / 0.062 / 0.073, against precision 0.030 / 0.052 / 0.061 / 0.076. Stage D: the functional receiver on the physical incident gives 0.003–0.024, against oracle precision 0.002–0.020. The scalar receiver on the physical incident gives 0.007–0.034, except 0.287 on E2_T1 light 119. |
| Joint functional composition | C1 PASS_LEARNED_H2_RECOVERY, 23 / 23. BEAM held_member FF 0.178–0.198 against bounds 0.476–0.587 with both seeds; FF is 2.9–3.3 × below the direction-only floor. Real families are non-inferior and better: LIGHT lobes 0.026–0.041; SSS_N5 0.021–0.037; SSS_N7 0.033–0.070. SYNTH collapsed in both arms (vacuous instances, disclosed). |
| Rank-constrained controls | C1 BEAM held_member directional kinds: FF_r16 0.30–0.35 and FF_r256 0.25–0.40, against FF 0.18–0.20. Stage D rendering (one seed): FF_r256 0.024–0.059 on E2, below FF (0.038–0.100); on N5 FF is below both rank arms. |
| Real Event-3 / HIGH | Stage D PASS_RENDERED_H2_ADVANTAGE. The FF component is closer to the physical oracle than SS by 1.9–10.7 × on 5 / 5 views with both seeds; native ECRO cohort flight is 0.44–0.85. G_D_frame is NOT_RESOLVED everywhere (component 0.02–0.13 % of HIGH). In the post-edit ROI the HIGH errors are FF 0.099 / 0.126, SS 0.100 / 0.138 and native 0.137 / 0.158, against reference precision 0.134 / 0.146. |
| Geometry-edit reuse | Stage E PASS_FROZEN_EDIT_REUSE. The moved-class FF table goes from 0.086–0.113 at T0 to 0.065–0.128 at T1, and the FF component from 0.038–0.100 to 0.059–0.067. The stale reuse is 0.66–0.77. The stationary class (2 receivers) is ill-conditioned. |
| Resources | Parameters: sender 18,440, functional receiver 39,943, scalar receiver 448. The cohort-scope intrinsic FF chain takes about 17 ms (contended), against 0.95–1.13 ms for the native whole-scene evaluation. alpha is 441 × the scalar state. The dense apparatus takes 3.9–5.1 s plus 0.14 s and 77–180 MB per cohort. C1 training was about 3 h for all arms on a shared GPU, not an economics measurement. |

Controls and their status:
- Required controls run: D0 native, D1 SS, D2 rank 16 / 256, D3 FF, D4 native coupling, physical oracle halves,
  receiver-only and sender-only oracles, the stale control, and the native seed spread.
- Rank arms were run with one seed. N7 has no rank checkpoint.
- No dense control exists for the receivers outside the cohort, because no learned chain exists for them.

### Observation

- The learned FF sender and receiver reproduce within-bin directional actions that the scalar chain cannot represent
  (C1). In rendering, the FF cohort component reproduces the physical within-patch gradients on the moved box-B face
  and on the SSS sphere near the floor contact.
- Native ECRO's cohort flight is uniformly dimmer than the physical component: −12 % / −14 % HIGH bias in the post-edit
  ROI against −4 % / −8 % for FF.
- At frame level, in full HIGH frames, ROI crops and near-contact regions, the arms cannot be told apart. The HIGH
  error maps show the reference noise and the shared native rest and tail. Example: N7's streak along the sphere–floor
  contact line, identical in every arm.
- No learned-arm stair-step, halo, reflection misplacement or discontinuity is visible at frame level. At component
  level the cohort's patch-support boundary is equally visible in the physical oracle.
- The FF subcell readout resolves within-patch structure on 6 of 7 views. It does not on E2_T0 fixture.
- Under the edit the rebuilt FF chain keeps its error level, while the stale output does not.

### Interpretation

Each line is one class of explanation.
- **Historical invalid experiments.** WL126C Stage C was not a test of the learned H2 operator: scalar-only input, no
  coupling, non-linear receiver, a workload stripped of scalar information. Its numbers stand as records. The
  architecture-level conclusion ("information or operator limit") was not supported and is replaced by the C1 / D / E
  evidence of this batch.
- **Physical representation limits.**
  - The bin-local incident projection preserves the measured receiver functionals but not the pointwise incident field
    (field L1 0.66–1.20).
  - Its diffuse probes are worse than the SH arms'.
  - On E2_T0 fixture the FF subcell readout carries no within-patch structure beyond the patch mean. Whether this is
    representation or sender-learning is not isolated.
- **Numerical limits.**
  - The WL126C estimators at 128 rays per address could not qualify actions.
  - In this batch: BEAMD lobes and the stationary edit class are unqualified or ill-conditioned.
  - Frame-level HIGH comparisons are limited by reference precision at this coverage.
- **Learning and supervision limits.**
  - The sender is the binding learned term.
  - The modular sender loss uses the exact functionals of the same 16 receivers, so transfer to other receivers is
    unmeasured.
  - SYNTH training collapsed in both arms.
  - End-to-end training without modular supervision was worse.
- **Operator capacity.**
  - The full angular operator beat the rank-constrained ones on the constructed BEAM workload (C1), but not in
    rendering on E2 (rank 256, one seed).
  - Capacity is not shown to be the limit on any rendered view.
- **Geometry coupling limits.**
  - With the native eight relation rays (196 / 899 hits against 182,665 / 435,571 dense) most of the rendered advantage
    is lost.
  - Every positive H2 result here is conditional on dense coupling. That coupling is an experimental apparatus, not a
    production relation.
- **Rendering integration limits.**
  - The chain covers one 16-receiver Lambertian cohort per view.
  - Only the diffuse probes of the learned receiver enter the readout.
  - The component is too small a share of HIGH for frame-level resolution.
  - Event ownership is unchanged, and LOW, REST and TAIL are bit-paired.
- **Engineering economics.**
  - At cohort scope the intrinsic functional chain costs 15–18 × the native whole-scene evaluation (contended). It is
    dominated by the full-operator sender: 9–10 ms against 1.1–1.5 ms for the rank arms and 0.6–0.9 ms for SS.
  - The dense apparatus costs seconds per cohort.
  - Whole-scene and uncontended costs were not measured. Their difference from the dense apparatus is not a production
    latency.

### Unresolved Question

1. **Frame-level effect.**
   - Does the rendered component advantage change HIGH or the complete frame where the learned component is a
     resolvable share?
   - Missing evidence: a workload or coverage where the cohort is a large share of HIGH, with a HIGH reference whose
     precision is below the expected arm difference.
2. **Transfer.**
   - Does the learned sender / receiver transfer to receivers and senders outside the trained cohort?
   - Missing evidence: held receivers that are absent from the sender's action loss.
3. **Non-Lambertian receivers in the readout.**
   - Only diffuse probes entered the camera readout.
   - Missing evidence: rendered glossy receivers of the learned chain.
4. **Production geometry coupling.**
   - The advantage depends on dense coupling; the native relation rays lose most of it.
   - This belongs to the separate geometry-coupling track.
5. **Full versus rank-constrained operator in rendering.**
   - Missing evidence: rank arms with two or more seeds on rendered views.
6. **SYNTH collapse.**
   - The cause was not isolated: initial output scale against the target was suspected.
   - Whether a stabilised recipe learns SYNTH was not measured.
7. **Edit scope.**
   - One edit, a moved receiver box with static senders.
   - Missing evidence: stationary receivers with a qualified signal, and a sender-moving edit.
8. **E2_T0 fixture.**
   - Why the FF subcell readout carries no within-patch structure there was not attributed.
9. **Economics.**
   - Missing evidence: uncontended, whole-scene intrinsic cost.

### Architecture Verdict

Every verdict is scoped to the measured fixtures: E2 glossy room, N5, N7 and one E2 box edit. It is also scoped to
dense experimental coupling, Lambertian cohort receivers and the frozen C1 recipe.

| # | Item | Verdict | Basis |
|---|---|---|---|
| 1 | Independent functional outgoing transport | CONDITIONALLY SUPPORTED | WL126 Stage A outgoing port qualified (historical). B'' A4 outgoing + P4L within 0.022 of the physical source. A learned FF sender realises it (C1, D). Conditional on dense coupling. |
| 2 | Local functional incident transport | SUPPORTED for receiver actions; NOT SUPPORTED for pointwise reconstruction | B'' 53 / 53. Directional actions within 0.018–0.122; field L1 0.66–1.20 (pointwise fidelity not required by the contract). |
| 3 | Physical directional response | SUPPORTED | C0: within-bin direction alone separates scalar-equal sources (0.84–1.14, floor 8–12 × precision). B'' P4L preserves it. Real-scene families are precision-qualified but carry no linear-witness gain. |
| 4 | Functional composition | CONDITIONALLY SUPPORTED | Physical chain (B'') and learned chain (C1 23 / 23; D 5 / 5) on dense coupling. Under native relation rays most of the advantage is lost (D4). |
| 5 | Learned functional sender | CONDITIONALLY SUPPORTED | Below the scalar floor on BEAM and non-inferior or better on the real families with both seeds. It is the binding rendered residual. SYNTH training collapsed. The action loss uses the evaluated receivers, so transfer is unmeasured. |
| 6 | Learned functional receiver | SUPPORTED (cohort receivers) | On the physical incident: 0.003–0.024, near oracle precision, including the moved receivers after the edit, where the scalar receiver reaches 0.287. |
| 7 | Functional response-table utility | CONDITIONALLY SUPPORTED at component level; INCONCLUSIVE at frame level | Subcell readout better than SS on 7 / 7 views and below the patch-mean floor on 6 / 7. No frame-level resolution. |
| 8 | Rank-constrained versus proposed operator utility | INCONCLUSIVE | Full operator better on BEAM in C1; rank 256 not worse in E2 rendering and FF better on N5 (one rank seed). |
| 9 | Actual Event-3 / HIGH fidelity | SUPPORTED for the rendered cohort component; INCONCLUSIVE for frame-level HIGH | PASS_RENDERED_H2_ADVANTAGE 5 / 5. G_D_frame NOT_RESOLVED on every view (component 0.02–0.13 % of HIGH). Post-edit ROI differences are within reference precision. |
| 10 | Frozen-weight geometry-edit reuse | CONDITIONALLY SUPPORTED | PASS_FROZEN_EDIT_REUSE, one edit, moved receivers. Stale 0.66–0.77 against rebuilt 0.06–0.07. The stationary class is not interpretable. |
| 11 | Intrinsic mechanism economics | INCONCLUSIVE | Cohort-scope intrinsic chain about 17 ms contended, already above the 10 / 15 ms objectives for one 16-receiver cohort, and 15–18 × the native whole-scene evaluation. Whole-scene and uncontended cost are unmeasured. The dense apparatus (seconds per cohort) is not a mechanism cost. |

**Final conditional H2 verdict: CONDITIONALLY SUPPORTED (component level, dense coupling).**

The completion question is: "Under sufficiently accurate geometry coupling and a qualified physical workload, does
the actual learned H2 architecture preserve useful spatial-angular transport information beyond native scalar ECRO,
and does that advantage survive learned composition and actual HIGH rendering?"
- On the measured workloads, with the actual learned sender and receiver and dense geometry coupling, it preserves
  within-bin transport information beyond native scalar ECRO and beyond a learned scalar chain.
- The advantage survives learned composition (C1) and the actual ECRO camera readout as a rendered HIGH component
  (Stage D). It also survives a frozen-weight geometry edit on the moved receivers (Stage E).
- Whether it changes the complete HIGH frame is unresolved: at this coverage the frame cannot separate the arms.
- The condition is binding. Under the native relation rays most of the advantage is lost.
- Production geometry-coupling feasibility, transfer beyond the trained cohort, non-Lambertian readout and
  production cost remain separate unresolved questions.
- H2 is not adopted. Nothing in this batch is merged or authorised as a successor.

### Scoped interpretation of WL126C Stage C (restated)

- The executed WL126C learned workload did not meet its declared distinguishability condition: held range
  0.0259 / 0.0251 < 0.10.
- It did not instantiate the H2 chain: no functional source reached any arm, there was no coupling, and the receiver
  was non-linear.
- Its numerical failure remains historical evidence. Its architecture-level conclusion is not supported by that
  experiment.
- The qualified learned experiment of this batch (C0 / C1 / D / E) is the evidence for the learned H2 question.

### Tracks kept separate

1. **H2 conditional functional transport viability.** This batch.
2. **Production geometry-coupling redesign.** Not touched.
   - This batch records the dependency: the H2 advantage measured here requires dense coupling, and the native eight
     relation rays lose most of it (D4).
   - Whether a production relation can deliver the required coupling is the deferred question of that track.
3. **Mesh-space patch partitioning.** Not touched.
4. **Future internal dielectric transport.** Not touched.

No track is implemented or authorised here.

### Living documents

- `docs/plans/H2_FUNCTIONAL_TRANSPORT_CONTRACT.md` receives an appended WL126D section. Another session's
  uncommitted edits to that file are left in the working tree and are not committed by this batch.
- `docs/Architecture.md` already lists H2 as an open, unadopted candidate contract and links the plan. No contract
  changed, so it is not edited.
- The roadmap and baseline documents are not changed.

### Reproducibility

- **Branch and base.** Branch `ecro_lr3_adapter`, base `8f639232`.
- **Commits.**
  - Stage B'': freeze `6dafc442`; amendment A1 `2ebee250`.
  - C0: freeze `966c4023`.
  - C1: freeze `7a837d2d`; result `714ff9b7`.
  - Stages D / E: freeze `735c6a2e`; result: this commit.
- **Protocol.** `experiments/ecro_dft126d/protocol126D.json`, sections `stageBpp`, `stageC0`, `stageC1`, `stageD`,
  `stageE`. Each run records hashes of its protocol section, modules and inputs in `run_identity.json`.
- **Commands.**
  - `render126d.py results/dft126d/stageD --control results/dft126d/stageD.control.json`, through
    `results/dft126d/stageD.sh`.
  - Earlier stages: see their sections.
  - Package: `package126d.py results/dft126d/stageD evaluation/126D`.
- **Checkpoints.** `results/dft126d/stageC1/checkpoints/*.pt`, hashed in `results/dft126d/stageD/run_identity.json`.
- **Seeds.** Learned seeds 1268101 and 1268102. Native seeds 1 and 2. Physical seed base 21268801 + index · 104729.
- **Draws.** E2 draws 869201 and 869753. SSS registry seeds.
- **Environment.** Local RTX 5080 (16 GB, driver 610.88), Python 3.11.9, PyTorch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit
  0.4.6, NumPy 1.26.4. Shared with the owner's interactive use under the duty cap.
- **External inputs.** `experiments/ecro_dft126c/incident126c.py` (another session's uncommitted file), sha256
  `55fb511f…`, recorded in the protocol.
- **Raw data.** Local `results/dft126d/{audit, stageBpp, stageBpp_A1, stageC0, stageC1, stageD}`. Development runs in
  `results/dft126d/dev_*`.
- **Reviewer package.** `evaluation/126D/index.html` and `index.pdf`, sha256 `312afa9f…`. The manifest lists every
  file with its sha256.
