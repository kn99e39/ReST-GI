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
