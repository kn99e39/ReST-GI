# Worklog — WL122 Continuous Local Transport Operator: Rapid Feasibility (2026-12-07)

- **Batch class:** regular numbered batch (AGENTS.md numbering policy). It tests a new representation hypothesis: a joint spatial-angular
  local basis on every input cell, with a coefficient-space operator b = T a, instead of a piecewise-constant cell table. Research id
  CL122. Lineage WL119B / WL120 / WL121 → WL122.
- **Branch / worktree:** `ecro_dielectric`, `.claude/worktrees/d01`. Nothing merged and nothing pushed by this batch.
- **Machine:** the owner placed the batch on the local RTX 5080 16 GB (「다음 작업은 5080으로 진행해보자」, 2026-12-07), driver 610.88.
  LabServer69 was not used; WL121's held-out references were copied from its run (§2.2).
- **Protocols:**
  - Stage A: `experiments/ecro_cl122/protocol/cl122.json` (sha256 `d491cd16…9451f441`), produced by `make_protocol122.py` from the
    frozen tree. It holds rule texts, constants, budgets, seeds, light sets, development exposure, pre-freeze changes and the sha256
    of every code file.
  - Stage B: `experiments/ecro_cl122/protocol/cl122_stageB.json` (sha256 `7980cb1c…3eefdb1b`), produced by `make_protocolb122.py`
    after the Stage A result and before any Stage B evidence. It records which Stage A result was known at that freeze.
- **Freeze commits:** Stage A `26b9e57c` (2026-12-07 21:37, before any Stage A evidence); Stage B `4a481985` (22:08, before any Stage B
  evidence). No amendment.
- **Primary runs:** two detached chains on the 5080, run root `results/cl122/primary` (gitignored).
  - Stage A: 21:37:14 to 21:53:49 (local clock), one start, DONE; contract tests T1–T6 pass for all three objects.
  - Stage B: 22:09:01 to 22:21:50, one start, DONE; contract tests TB1–TB5 pass.
- **Reviewer package:** `evaluation/122/` (index.html / index.pdf with one figure per page, manifest with sha256, review copies of the
  decision files and both protocols).
- Every number below is **[WL122 primary]** unless it is marked otherwise. Numbers from WL121 carry the label [WL121 primary]. No
  earlier evidence, protocol or verdict was changed.

## 1 Question and scope

**Completion question (owner brief).** Can a continuous local transport operator, with joint spatial-angular local bases on input cells
and an oracle-projected coefficient operator, represent sub-cell transport better than refining the cell grid at the same cost? Can it
do so with one contract for concentrated and distributed transport, with ECRO's practical source, and through composition without state
growth?

**Brief questions.**
- Q1: Does the operator give sub-cell efficiency compared with grid refinement at matched cost?
- Q2: Does one contract serve concentrated and distributed transport?
- Q3: Does the advantage survive ECRO's practical source?
- Q4: Does composition work without state growth or ray expansion?
- Q5: Is the operator's cost compatible with a learned HIGH operator?

**Scope.**
- **Stage A (single event).** First-object transport: light → object → first room hit. Every smooth-dielectric branch carries exact
  Fresnel factors; the opaque control has one Lambert reflection. The estimand is the 1 cm disk average of the resulting room
  irradiance, the WL121 estimand.
- **Scene.** The WL121 room, objects and estimands, imported unchanged from `experiments/ecro_rc121`:
  - S: glass sphere, IOR 1.5.
  - LZ: biconvex lens, IOR 1.5.
  - O: opaque Lambert sphere, albedo 0.5 (distributed control).
- **Stage B (composition).** Two-event workloads on S only (§2.5).
- **Exclusions (brief).** No material-specific pipeline, no classifier, no HF field, no broad basis search, no generator training, no
  ECRO integration, no adoption, no successor.
- **Not covered.** Rough dielectrics, conductors, subsurface media, dynamic geometry, learned operators, and any path family beyond the
  two Stage B chains.

## 2 Implementation Fact

### 2.1 Candidate (op122)

- **Input cell.** An object patch × incident-direction bin, using the WL121 layout. For O, the cell is a patch × one window over all
  directions (E1 / S1).
  - Canonical coordinates s ∈ [0, 1)^4 are the patch parameters and bin parameters; they invert WL121's cell sampler exactly (T3).
  - Uniform s means uniform area × solid angle.
- **Local basis.** Orthonormal tensor Legendre polynomials on the unit cube, total degree ≤ d. That gives M = 1 / 5 / 15 inputs and
  N = 1 / 3 / 6 outputs for d = 0 / 1 / 2.
- **Input state.** Flux moments c_m = Σ φ_k p_m(s_k) over the source rays. Encoding discards the rays: no per-ray information is kept
  after encoding.
- **Output state.** Room irradiance moments b_n = ∫ E χ_n dA, with χ_n = q_n(t) / cs on a room cell of side cs. The reconstruction is
  E = Σ b_n χ_n.
- **Operator.** For each (room cell j, input cell i), an N × M block T = K G^-1:
  - K[n, m] = ∫ cos p_m τ χ_n(y(s)) ds;
  - G is the Gram matrix ∫ cos p_m p_m' ds;
  - both are Monte-Carlo estimates on the same cell-uniform exact samples (a ratio estimator).
- **Properties.**
  - d = 0 is exactly WL121's cell table G (T1: max relative difference 2.0e-8 on S, 1.9e-8 on LZ).
  - The operator is linear and source-independent. It is deterministic per seed, and applying sources leaves its bytes unchanged
    (T6).
  - There is no training: T is an oracle projection of the exact transport for this fixed geometry.
- **Readout.**
  - *Painted:* exact integrals over each evaluation bin.
  - *Continuous:* a polar-quadrature disk readout of the reconstructed field.
  - The two agree on the held-out lights (§3.6).
- **Persistent bytes.** A C block costs 8 + 4 N M bytes (int32 row and column, float32 values). A G entry costs 12 bytes.
- **Capacity ladder** (din, dout, room level), declared before evidence: C11_2, C11_4, C22_2, C22_4. Room level 1 / 2 / 4 / 8 means
  25 / 12.5 / 6.25 / 3.125 cm room cells. The object input level is E for S and LZ, and E1 for O.
- **Grid family (G arms).**
  - S / LZ: input level E, S or F × room level 1, 2 (E only), 4 or 8.
  - O: input level E1 or S1 × room level.
  - Per-cell construction samples: E 8192, S 1024, F 256, E1 65536, S1 8192.
- **Matched-budget rule.** For each rung and estimand, the comparison grid is the G arm with the smallest error among those with bytes ≤
  the rung's bytes. If none fits, it is the smallest G.
  - This is selected per estimand, which is conservative for C.
  - WIN means the paired upper bound dhi < 0; LOSS means the paired lower bound dlo > 0.
- **Sources.**
  - Practical (p): ECRO's NEE budget, 16 points per patch × 64 light samples.
  - Dense (d): 2^20 light samples on the object.
  - Both are encoded once into c; the rays are then discarded.

### 2.2 Evaluation

- **Lights.** The 32 WL121 held-out lights (`c2_lights()[128:160]`). Development used `c2_lights()[96:128]` only, apart from the
  disclosure in §2.4.
- **References.** WL121's held-out reference halves, query points and reference cell averages (Gstar) are copied from the WL121 run.
  The job checks query equality and read pixel counts.
- **Metric.** The WL121 debiased relative L2 error. It removes reference and arm Monte-Carlo noise using independent halves and two
  independent arm constructions (A / B).
- **Intervals.** 95 % cluster bootstrap over lights (2000 resamples); paired differences between arms.
- **Every G and C arm is computed here on identical samples.** Sources are regenerated with WL121 seeds. The practical sphere source is
  bitwise identical across machines; the lens and dense sources are not.
- **WL121 relation arm R.** Copied and descriptive only. It has a different state contract: the per-source input is the practical ray
  list.
- **Cross-check.** The locally recomputed G_F_8_p equals WL121's to within its noise: S floor_caustic 0.376 vs [WL121 primary] 0.375;
  LZ focal 0.3025 vs 0.3017.

### 2.3 Frozen Stage A rules (verdicts122.py)

- **Constants.** TOL 0.05; DIST_MARGIN 0.02; COEF_CAP 4 GiB per object.
- **Estimand sets.**
  - Gated concentrated: S floor_caustic, LZ focal, LZ read_VTL.
  - Descriptive concentrated: S read_V0, LZ annulus.
  - Distributed: O ceiling, floor_far, floor_near, walls.
- **H_EFF (per source regime).**
  - SUPPORTED: some rung WINs every gated concentrated estimand against its matched grid.
  - CONDITIONAL: no rung does that, but some rung has ≥ 2 WIN and no LOSS.
  - NOT_SUPPORTED: otherwise.
- **H_DIST (per rung, practical source, against the matched grid on the four O estimands).**
  - FAIL: any dlo > DIST_MARGIN.
  - PASS: every dhi < DIST_MARGIN.
  - INCONCLUSIVE: otherwise.
- **H_SRC.**
  - NO_IDEAL_ADVANTAGE: the dense-source H_EFF is NOT_SUPPORTED.
  - REMOVED: the dense-source H_EFF holds but the practical-source H_EFF fails.
  - RETAINED: otherwise.
- **Stage B gate.** A rung qualifies if it (i) WINs every gated estimand under the practical source, (ii) has H_DIST ≠ FAIL and (iii)
  has bytes ≤ COEF_CAP on every object. The qualifying rung with the fewest bytes is the Stage B rung. Otherwise Stage A stops with the
  named stop condition.

### 2.4 Pre-freeze development changes and exposure (disclosed in the protocol)

- **Construction memory.**
  - The first development probe accumulated full-dimension float64 moments and overcommitted the 16 GB card (15.8 GB). The process
    was killed.
  - Construction now completes T per input-cell chunk in float32 and stores it on the host. Application moves one configuration to
    the GPU at a time.
- **Painting.** The midpoint rule left a 1e-5 energy error, so painting now integrates exactly over each evaluation bin.
- **T4 redesign.**
  - The first T4 compared the operator against a practical source. That measures representation error, not the contract.
  - It was replaced by a test of projection exactness in expectation, for a source in the polynomial span.
  - The O sample count was raised: the first count was noise-limited at 0.12 against 0.05.
- **Refinement grids.**
  - rep121.construct stores its tables on the GPU as int64 / float64; at input level F it reached 15.9 GB.
  - The S / F grids are therefore built by op122's d = 0 path, which is identical to WL121 G on the same samples (T1).
- **Empty-chunk guard.** One lens chunk had no valid room hit in one branch and raised a reshape error; construction now skips empty
  chunks and branches.
- **Ladder bound.** Level-8 outputs with dout > 0 were not included. The level-8 d = 0 table is 2.9× the level-4 one, so (2,2,8) would
  be about 9–11 GB per dielectric object, above the cap.
- **COEF_CAP.** It was set after the development size probe and disclosed as such. Probe sizes for S / LZ / O:
  - (2,2,4): 3.17 / 3.76 / 0.05 GB;
  - (2,2,2): 0.93 / 1.19 / 0.014 GB.
  The probe (4 dev lights) also showed dev-light errors. They did not change the ladder or any rule.
- **Exposure disclosure.** The end-to-end pipeline smoke test ran on 2 held-out lights at scale 0.02 instead of development lights,
  and its analysis output was printed before the freeze.
  - Nothing (ladder, rules, thresholds, cap, estimands) was changed after it.
  - The smoke files are not evidence.
- **Stage B before its freeze (dev lights only).**
  - testb122 passes.
  - One dev light ran at full scale for time and memory.
  - TB2 total-ratio diagnostic (§3.7): A_rs at input level E captures 0.979 / 0.983 of the forward-encoded total; at level S, 0.996 /
    1.000. Cause: E direction bins are defined about the patch-centre normal, so on a large curved patch part of the local outward
    hemisphere lies in no bin. This was kept unchanged; it is the Stage A object-cell domain, and it enters the measured SEQ − DIR
    difference.

### 2.5 Stage B design (stageb122.py)

The design was entered through the frozen gate, with rung C11_2. The object is the glass sphere S. Neither workload is in the Stage A
estimand family.

**B1 (concentrated → distributed).**
- Path: light → S (exact split) → first room hit y1 → Lambert reflection with the face albedo → second room hit y2.
- Estimand: 1 cm disk-averaged irradiance of the y2 deposits.
- Lambert rays from the room that hit S are excluded (another path family).

**B2 (distributed → concentrated; the HIGH path family light → diffuse → glass → room).**
- Path: light (sphere emitter) → first room hit y0 → Lambert reflection → S (exact split) → room hit y3.
- Estimand: the y3 deposits.
- Rays that hit S first are excluded; only Lambert rays that hit S are kept.

**Operators.** All are oracle-projected from cell-uniform exact samples; d = 0 is the grid special case.
- **T_S:** the Stage A object operator.
- **T_rr:** room → room Lambert transfer in room moments. The room basis is orthonormal, so the input Gram is the identity.
- **A_rs:** room irradiance moments → object-cell incident flux moments. Cell-uniform samples are traced backwards from the object
  surface; the cell measure is patch area × bin solid angle.
- **T_D1, T_D2:** the composed operators, projected directly with no intermediate projection.

**Chains.**

| Scenario | SEQ (sequential coefficient application) | DIR (directly projected) | Intermediate state |
|---|---|---|---|
| B1 | T_rr · T_S | T_D1 | room moments |
| B2 | T_S · A_rs | T_D2 | object-cell moments |

- **Grid composition GSEQ_<lv>_<l>.** The same chains with d = 0, at object input level lv ∈ {E, S, F} and room level l. GDIR_<l> is
  the directly composed grid and is descriptive.
- **Sources.**
  - B1 uses the practical object source of Stage A.
  - B2 uses the light's direct irradiance on the room, encoded from 2^22 emitter rays into room moments.
  - In both, the rays are discarded after encoding.
- **References.** 2^24 (B1) and 2^26 (B2) physical paths per light, in two halves.
- **Arm bytes.** The sum of the persistent bytes of the arm's operators.

**Frozen Stage B rules (verdictsb122.py).**
- **Estimand sets.** Gated: ceiling, walls, floor_far, floor_near. Descriptive: floor_caustic.
- **H_COMP (one arm against its matched grid composition).**
  - SUPPORTED: every gated estimand WINs.
  - CONDITIONAL: no LOSS and ≥ half WIN.
  - NOT_SUPPORTED: otherwise.
- **H_INTER.**
  - PRESERVED: SEQ keeps an advantage (H_COMP SUPPORTED or CONDITIONAL).
  - DESTROYED: SEQ does not, while DIR does.
  - NO_INTRINSIC_ADVANTAGE: neither does.
- **STAGE_B.**
  - COMPOSES: SEQ SUPPORTED in both scenarios.
  - CONDITIONAL: neither scenario NOT_SUPPORTED.
  - STOP: otherwise, naming the failing scenario and its H_INTER label.

### 2.6 Code

All code is in `experiments/ecro_cl122/`:
- `op122.py` — candidate;
- `jobs122.py` — Stage A object job;
- `test122.py`, `testb122.py` — contract tests;
- `verdicts122.py`, `verdictsb122.py` — frozen rules;
- `analyze122.py`, `analyzeb122.py` — analysis;
- `fig122.py`, `figb122.py` — figures;
- `stageb122.py` — Stage B;
- `make_protocol122.py`, `make_protocolb122.py` — protocols;
- `chain122.sh`, `chainb122.sh` — chains;
- `dev122.py` — development probe; not evidence.

### 2.7 Post-run, descriptive only

`post122_relation_fig.py` writes two outputs that no decision reads:
- `results/cl122/primary/post/post_fig_concentrated_error_vs_bytes_with_wl121_relations.png`, the Stage A practical-source error vs bytes
  with WL121's R arms added;
- `post_relation_comparison.json`.

It was written after both chains completed, and its figure is in the package.

`package122.py` builds `evaluation/122` (presentation only). The chain's render of the opaque control from view V0 is not in the package:
V0 sits outside the open front of the room, so that render is black in every panel (manifest note).

## 3 Measurement

### 3.1 Contract tests

**Stage A (all_ok):**

| Test | S | LZ |
|---|---|---|
| T1 constant basis, max relative difference to WL121 G | 2.0e-8 | 1.9e-8 |
| T4 projection exactness in expectation: top-20 relative L1 / total ratio | 0.015 / 1.00003 | 0.015 / 1.0001 |
| T5: paint − b0 | 0.0 | — |

T2 (zero / superposition), T3 (canonical coordinates invert the sampler: cell match 1.0), T5 and T6 pass on all objects.

**Stage B (all_ok):**
- TB1 (T_rr exact in expectation): top-20 relative L1 0.023, total 1.000.
- TB2 (A_rs semantics): 0.040 / 0.981 (§2.4).
- TB3 (energy, output / reference):

  | | B1 | B2 |
  |---|---|---|
  | SEQ | 1.026 | 0.984 |
  | DIR | 1.004 | 1.010 |

- TB4 (zero / superposition) and TB5 (bitwise determinism of all four operator kinds) pass.

### 3.2 Stage A verdicts (frozen rules)

| Label | Value |
|---|---|
| tests_ok | True |
| H_EFF_practical | **SUPPORTED** |
| H_EFF_dense | **SUPPORTED** |
| H_DIST | C11_2 PASS, C11_4 PASS, C22_2 PASS, C22_4 INCONCLUSIVE |
| H_SRC | **RETAINED** |
| Stage B gate | passed; rung **C11_2** (no rung had a failing reason) |
| STAGE_A | **PROCEED_TO_B** |

Every rung WINs all three gated estimands, under both source regimes.

### 3.3 Stage A, concentrated estimands (practical source)

Values are C error / matched grid (its error) / paired d [95 % CI]. Bytes are persistent operator bytes per object.

| Rung | S bytes | LZ bytes | S floor_caustic | LZ focal | LZ read_VTL |
|---|---|---|---|---|---|
| C11_2 | 172 MB | 219 MB | 0.493 / G_E_4 (0.675) / −0.182 [−0.197, −0.164] | 0.312 / G_E_4 (0.599) / −0.287 [−0.309, −0.267] | 0.319 / G_F_1 (0.570) / −0.251 [−0.381, −0.224] |
| C11_4 | 586 MB | 694 MB | 0.444 / G_S_4 (0.634) / −0.191 | 0.299 / G_S_4 (0.575) / −0.276 | 0.303 / G_F_1 (0.570) / −0.267 |
| C22_2 | 932 MB | 1.19 GB | 0.318 / G_F_4 (0.466) / −0.147 [−0.163, −0.129] | 0.160 / G_F_4 (0.327) / −0.167 | 0.181 / G_F_4 (0.341) / −0.160 |
| C22_4 | 3.17 GB | 3.76 GB | 0.293 / G_F_8 (0.376) / −0.083 [−0.094, −0.071] | 0.156 / G_F_8 (0.303) / −0.146 | 0.179 / G_F_8 (0.317) / −0.138 |

- **Best grid at any size.** G_F_8: 1.62 GB (S) and 1.78 GB (LZ); errors 0.376 / 0.303 / 0.317.
- **Every C error is INADEQUATE** against TOL 0.05. The smallest is LZ focal 0.156 (C22_4).
- **Dense source.** The values are within 0.021 of the practical ones. For example, C11_2 S floor_caustic is 0.479 vs G_E_4_d 0.669, and
  C22_4 S floor_caustic is 0.272 vs G_F_8_d 0.354. All rungs WIN.
- **Descriptive concentrated (practical).**

  | Rung | S read_V0 | LZ annulus |
  |---|---|---|
  | C11_2 | 0.474 vs G_E_4 0.678 | 0.500 vs 0.657 |
  | C22_2 | 0.272 vs G_F_4 0.448 | 0.369 vs 0.507 |
  | C22_4 | 0.247 vs G_F_8 0.349 | 0.360 vs 0.437 |

  Every rung has dhi < 0 on both.
- **Ladder returns.** On S floor_caustic, C22_2 → C22_4 costs 3.4× the bytes for 0.318 → 0.293. C11_2 → C22_2 costs 5.4× for 0.493 →
  0.318.

### 3.4 WL121 relation arm R (descriptive; different state contract)

Practical source; bytes are [WL121 primary] persistent bytes.

| Arm | Bytes (S / LZ) | S floor_caustic | LZ focal | LZ read_VTL | S read_V0 |
|---|---|---|---|---|---|
| R_E | 3.4 / 6.1 MB | 0.200 [0.186, 0.217] | 0.084 | 0.095 | 0.183 |
| R_S | 40 / 71 MB | 0.131 | 0.058 | 0.076 | 0.113 |
| R_F | 139 / 240 MB | 0.127 [0.118, 0.137] | 0.039 | 0.046 | 0.115 |

- R's per-source input is the practical ray list: 0.40 MB per source for S and 1.05 MB for LZ ([WL121 primary]).
- C's per-source input state, the moment vector, is 69 KB (C11) / 178 KB (C22) for S and 120 KB (C11) for LZ.
- R_E, at 3.4 / 6.1 MB, has a lower error than every C rung (172 MB to 3.76 GB) on all four concentrated estimands; for example
  0.200 on S floor_caustic against C22_4's 0.293 at 3.17 GB.

### 3.5 Stage A, distributed control (O, practical source)

| Rung | Bytes | ceiling | floor_far | floor_near | walls | H_DIST |
|---|---|---|---|---|---|---|
| C11_2 | 2.6 MB | 0.075 | 0.095 | 0.176 | 0.045 (PRECISION_LIMITED) | PASS |
| C11_4 | 9.0 MB | 0.067 | 0.117 | 0.172 | 0.035 | PASS |
| C22_2 | 14.0 MB | 0.064 | 0.124 | 0.163 | 0.039 | PASS |
| C22_4 | 48.8 MB | 0.094 | 0.151 | 0.135 | 0.094 | INCONCLUSIVE |

- **Matched grids.**
  - C11_2–C22_2: mostly G_S1_1, at 0.102 / 0.140 / 0.318 on ceiling / floor_far / floor_near.
  - Walls: G_E1_4 0.075 for C11_2, G_E1_8 0.071 for C11_4 and C22_2.
  - C22_4: G_S1_8 / G_S1_4.
- **Best O grid at any size:** 0.071 / 0.098 / 0.179 / 0.053.
- **C22_4.** Ceiling and walls are 0.094 against 0.071 / 0.053, and floor_far is 0.151 against 0.098. The intervals cross the 0.02
  margin without a demonstrated regression, hence INCONCLUSIVE.
- **Error trend.** With higher capacity the O errors do not fall monotonically: floor_far rises 0.095 → 0.151 from C11_2 to C22_4.

### 3.6 Stage A costs, state and positivity

**Construction** (one replicate, the 5080, oracle sampling):

| Object | Input level E | Input level F |
|---|---|---|
| S | 9 s | 34 s |
| LZ | 17 s | 82 s |

Peak allocated memory was 3.4 GB. The Gram condition number is ≤ 176 at d = 2.

**Per-source time** (median over held-out lights, S):

| Arm | Encode | Apply | Paint | Continuous disk readout |
|---|---|---|---|---|
| G_E_8 | 1.5 ms | 11.5 ms | 2 ms | 7.5 ms |
| C11_2 | 1.5 ms | 5.8 ms | 8 ms | 7.5 ms |
| C11_4 | 1.5 ms | 19 ms | 8 ms | 8 ms |
| C22_2 | 2 ms | 12 ms | 23.5 ms | 8 ms |
| C22_4 | 2 ms | 40 ms | 23.5 ms | 8.5 ms |

The dense source raises encoding to about 3 ms (2^20 rays).

**Continuous readout ≈ painted readout.** For example, S ceiling C11_2_d is 0.1769 vs 0.1768, and S floor_caustic is 0.4792 vs 0.4794.
The largest difference observed is 0.009 (S floor_far).

**Negative reconstructed flux** (|negative| / |total|; median over lights, maximum in parentheses):

| Object | C rungs | G arms |
|---|---|---|
| S | 2–3 % (up to 5.9 %) | 0 |
| LZ | 1–1.5 % | 0 |
| O | ≤ 0.4 % (C22_4: 3.2 %) | 0 |

T5 on the dense S source gave a 4.3 % negative fraction of the absolute flux. Total flux is conserved (T4 and T5 total ratios ≈ 1).

### 3.7 Stage B verdicts (frozen rules)

| Scenario | H_COMP (SEQ_C11_2) | H_COMP_DIR (DIR_C11_2) | H_COMP C22_2 (descriptive) | H_INTER |
|---|---|---|---|---|
| B1 | NOT_SUPPORTED | NOT_SUPPORTED | NOT_SUPPORTED | **NO_INTRINSIC_ADVANTAGE** |
| B2 | CONDITIONAL | CONDITIONAL | NOT_SUPPORTED | PRESERVED |

**STAGE_B = STOP (B1: NO_INTRINSIC_ADVANTAGE).**

### 3.8 Stage B, B1 (light → S → room → Lambert → room)

Values are error / paired d against the matched grid [CI]. The arm bytes are SEQ_C11_2 328 MB and DIR_C11_2 321 MB. The matched grid is
GSEQ_E_4 at 304 MB.

| Estimand | SEQ_C11_2 | DIR_C11_2 | GSEQ_E_4 |
|---|---|---|---|
| ceiling | 0.071 / −0.075 [−0.096, −0.057] WIN | 0.065 / −0.081 WIN | 0.146 |
| walls | 0.053 / −0.013 [−0.041, +0.006] (tie) | 0.036 / −0.030 [−0.066, −0.007] WIN | 0.066 |
| floor_far | 0.172 / **+0.078 [+0.032, +0.121] LOSS** | 0.177 / **+0.083 [+0.033, +0.130] LOSS** | 0.094 |
| floor_near | 0.044 / −0.013 [−0.021, −0.004] WIN (ADEQUATE) | 0.020 / −0.038 WIN | 0.057 |
| floor_caustic (descr.) | 0.070 / −0.026 [−0.042, −0.011] | 0.067 / −0.029 [−0.105, +0.012] | 0.096 |

- **floor_far across the grid family.**
  - E input: 0.139 / 0.103 / 0.094 / 0.099 at levels 1 / 2 / 4 / 8.
  - S input: 0.159 / 0.161 / 0.174.
  - F input: 0.163 / 0.175 / 0.186.
  - GDIR_4: 0.095. C22_2: SEQ 0.156, DIR 0.150.
  - Every arm with finer-than-E object-side resolution (S, F input levels, or degree ≥ 1 at E) lies at 0.15–0.19. The E-level grids
    lie at 0.094–0.14.
  - The arm-construction noise there is small (SEQ_C11_2 arm noise 0.023; reference noise 0.076). The cause is not isolated.
- **Noise.** On B1 ceiling and walls the SEQ_C11_2 arm noise is 0.16–0.19, above the debiased errors. Reference noise is 0.09–0.10.
- **SEQ − DIR (intermediate projection):** within noise for C11_2 on every B1 estimand except floor_near, +0.024 [+0.001, +0.047].

### 3.9 Stage B, B2 (light → room Lambert → S → room; HIGH family)

The arm bytes are SEQ_C11_2 177 MB and DIR_C11_2 116 MB. The matched grid is GSEQ_E_4 at 106 MB.

| Estimand | SEQ_C11_2 | DIR_C11_2 | GSEQ_E_4 |
|---|---|---|---|
| ceiling | 0.108 / −0.087 [−0.096, −0.078] WIN | 0.034 / −0.161 WIN | 0.195 |
| walls | 0.012 / −0.032 [−0.043, **+0.000**] (tie) | 0.000 / −0.044 [−0.055, 0.000] | 0.044 |
| floor_far | 0.037 / −0.046 [−0.058, −0.034] WIN (ADEQUATE) | 0.000 / −0.082 WIN | 0.082 |
| floor_near | 0.120 / −0.095 [−0.113, −0.076] WIN | 0.097 / −0.117 WIN | 0.215 |
| floor_caustic (descr.) | 0.178 / −0.178 [−0.188, −0.167] | 0.120 / −0.236 | 0.356 |

- **H_COMP CONDITIONAL.** SEQ has 3 WINs and walls is the tie: its dhi rounds to +0.0000, so the result is not counted as a WIN.
- **SEQ − DIR for C11_2 (the intermediate projection on object cells):**

  | Estimand | SEQ − DIR [CI] |
  |---|---|
  | ceiling | +0.074 [+0.054, +0.107] |
  | floor_caustic | +0.058 [+0.048, +0.067] |
  | floor_near | +0.023 [+0.018, +0.029] |
  | floor_far | +0.037 [−0.001, +0.044] |
  | walls | +0.012 [0.000, +0.033] |

- **The grid's own SEQ − DIR is larger at its finer room levels.** At E_4: ceiling +0.141, floor_caustic +0.190. At E_2: +0.105 and
  +0.104.
- **C22_2 (descriptive).**
  - SEQ_C22_2 is 960 MB, matched to GSEQ_F_4. Ceiling is a LOSS by the frozen rule: +0.004 [+0.00001, +0.009] (0.072 vs 0.068).
    Walls tie, floor_far and floor_near WIN. That makes it NOT_SUPPORTED.
  - DIR_C22_2 at 399 MB is ≤ 0.05 on every estimand: 0.001 / 0.000 / 0.000 / 0.029 on the gated estimands, and floor_caustic 0.048
    (PRECISION_LIMITED).
- **Noise.** Reference noise on B2 ceiling and walls is 0.19; on floor_far 0.11; on floor_near and floor_caustic 0.03 / 0.015.

### 3.10 Stage B costs and state

- **Intermediate state per light** (float32):

  | Chain | State |
  |---|---|
  | B1 SEQ_C11_2 | 27.6 KB of room moments (vs GSEQ_E_4 36.9 KB) |
  | B2 SEQ_C11_2 | 41.0 KB of object-cell moments + 27.6 KB of room moments |
  | B2 GSEQ_E_4 | 8.2 + 36.9 KB |
  | B2 GSEQ_F_* | 524 KB at the object stage |

  No arm keeps or expands rays.
- **Apply time per light (median).**

  | Arm | B1 | B2 |
  |---|---|---|
  | SEQ_C11_2 | 23 ms | 27 ms |
  | DIR_C11_2 | 26 ms | 24 ms |
  | C22_2 | 94–103 ms | 54–77 ms |
  | GSEQ_E_4 | 26 ms | 17 ms |

- **Operator build, per replicate:** T_S 47 s, T_rr 20 s, A_rs 5 s, T_D1 72–82 s. Peak allocated memory was 9.3 / 10.4 GB
  (replicates A / B); nvidia-smi showed up to 15.7 GB in use during application, caching allocator included.
- **Negative fraction (median):** SEQ / DIR C11_2 0.02 % (B1) and ≤ 0.002 % (B2); C22_2 up to 0.45 %. Grids have none.

### 3.11 Renders (descriptive)

- **Stage A** (fixture light, a development light; not held-out evidence).
  - C arms show visible cell-boundary discontinuities (blocky reconstruction); C22 shows dark blotches.
  - On the through-lens view VTL, C22 is closest to the reference brightness, while G_E_8 and G_S_8 are dark.
- **Stage B floor renders** (held-out light 0; a picture only, the estimands are the ROI values above).
  - B1: DIR_C11_2 and DIR_C22_2 are blocky and noisy; SEQ is smooth and close to P.
  - B2: SEQ and DIR show small square ring artifacts around the bright spot, and GSEQ_E_4 is blocky.

### 3.12 Time

| Event | Time (2026-12-07) |
|---|---|
| Brief received | 20:56 |
| Stage A freeze | 21:37 |
| Stage A chain | 21:37–21:54 (16.6 min) |
| Stage B freeze | 22:08 |
| Stage B chain | 22:09–22:22 (12.8 min) |
| Close-out | from 22:22 |

Primary 5080 compute was about 29 minutes. Development probes ran on dev lights between those times.

## 4 Observation

1. At matched persistent bytes, every capacity rung beats grid refinement on all three gated concentrated estimands, under both the
   practical and the dense source. The paired margin shrinks with size: from −0.18 to −0.29 at C11_2, to −0.08 to −0.15 at C22_4.
2. No rung reaches the 0.05 tolerance on a concentrated estimand. The best values are 0.29 (S caustic) and 0.16–0.18 (LZ), at 3.2–3.8 GB
   per object.
3. WL121's relation arm, which keeps the per-source ray list as its input state, reaches lower errors than every C rung at 1–3 orders
   of magnitude fewer persistent bytes (R_E 3.4–6.1 MB against 172 MB to 3.76 GB).
4. The O control does not regress beyond the margin for three rungs. The largest rung is INCONCLUSIVE, and its O errors rise with
   capacity.
5. C arms reconstruct negative flux (up to 5.9 % on S). Grid arms do not.
6. Concentrated → distributed composition (B1) loses on the far floor for both the sequential and the directly projected operator,
   while it wins on ceiling and near floor. The far-floor deficit is shared by every arm with sub-E object-side resolution.
7. Distributed → concentrated composition (B2, the HIGH family) keeps a matched-byte advantage on three of four gated estimands, with a
   tie on walls. Its sequential coefficient chain pays an intermediate-projection cost: a positive SEQ − DIR of up to 0.074. That cost
   is smaller than the grid's own.
8. Composition carries fixed-size coefficient states (27.6–68.6 KB per light for C11_2). No ray state is kept or expanded.

## 5 Interpretation

- **Single event.** Within one oracle-projected, fixed-geometry first-object event, a joint spatial-angular degree-1 / degree-2 local
  basis uses bytes more efficiently than refining the piecewise-constant grid. The gain is retained with ECRO's practical source.
  Absolute fidelity on concentrated transport stays far from the tolerance at any rung inside the cap. Per byte, the gain is smaller
  than what WL121 measured for per-ray relations, which carry a larger per-source state.
- **Composition.** The frozen Stage B rule stops at B1 because neither the sequential nor the directly composed coefficient operator
  beats the matched grid composition on all of B1's gated estimands. The intermediate projection is therefore not the cause of the B1
  failure (NO_INTRINSIC_ADVANTAGE). B2's PRESERVED label shows that the coefficient chain does not destroy the information on the
  HIGH-family path within this fixture; it does lose part of it (SEQ − DIR > 0).
- **What was not measured.**
  - **Learnability.** No generator was trained; T and the input moments come from exact transport.
  - **Dynamic reuse.** T is source-independent by construction (T6), but every geometry change requires reconstruction: 9–82 s per
    object per replicate in this implementation.
  - These results bound ideal utility only.

## 6 Unresolved Question

- The cause of the B1 far-floor deficit shared by all sub-E object-side arms is not isolated. One hypothesis, not tested: heavy-tailed
  near-corner variance in the second Lambert bounce, interacting with finer object-side cells.
- Whether the negative reconstructed flux matters for a passivity-constrained HIGH operator is not measured.
- The cell-boundary discontinuities in the renders are not quantified by any estimand.
- Whether the O error rise with capacity is projection noise (fewer effective samples per moment) or a bias is not attributed.
- The E-bin domain effect (A_rs(E) captures about 98 % of the total) contributes to B2's SEQ − DIR. Its share was not separated.

## 7 Architecture Verdict

**Frozen labels.**

| Stage | Label | Value |
|---|---|---|
| A | H_EFF_practical | SUPPORTED |
| A | H_EFF_dense | SUPPORTED |
| A | H_DIST | PASS for C11_2 / C11_4 / C22_2; INCONCLUSIVE for C22_4 |
| A | H_SRC | RETAINED |
| A | STAGE_A | PROCEED_TO_B (C11_2) |
| B | B1 | H_COMP NOT_SUPPORTED, H_INTER NO_INTRINSIC_ADVANTAGE |
| B | B2 | H_COMP CONDITIONAL, H_INTER PRESERVED |
| B | STAGE_B | **STOP (B1: NO_INTRINSIC_ADVANTAGE)** |

The brief's stop condition "no quality-cost advantage over grid refinement" is reached for composition in B1. It is not reached for
single events.

**Answers to the brief's questions** (fixed geometry, oracle projection, one glass sphere, one lens, one Lambert control):

- **Q1 — sub-cell efficiency vs refinement.** Yes, for single events at matched bytes, on every gated concentrated estimand and every
  rung. No rung reaches adequate absolute quality. Per byte, the gain is smaller than that of WL121's per-ray relations (different
  state contract).
- **Q2 — one contract for concentrated and distributed.** For single events, the same contract does not regress the Lambert control
  beyond the margin at three of four rungs; the fourth is INCONCLUSIVE. For composition, concentrated → distributed (B1) is
  NOT_SUPPORTED.
- **Q3 — practical source.** The advantage is retained (H_SRC RETAINED). Practical and dense results differ by ≤ 0.02, and the
  per-source state is a fixed moment vector (69–178 KB).
- **Q4 — composition without state growth.** States are fixed-size coefficient vectors and no ray expansion is needed.
  - B2 (distributed → concentrated) keeps the advantage, CONDITIONAL.
  - B1 does not, NO_INTRINSIC_ADVANTAGE. The frozen Stage B outcome is STOP.
- **Q5 — operator cost compatible with learned HIGH.**
  - *Measured:* per object, oracle operators of 172 MB to 3.8 GB; construction of 9–82 s per replicate; application of 6–40 ms per
    source (23–27 ms per two-event chain); negative lobes.
  - *Not measured:* compatibility with a learned HIGH operator — whether a generator can produce T blocks or moment-space outputs,
    their size in a learned form, and a passivity constraint on a non-positive basis.

**Ideal utility vs learnability vs dynamic reuse.**
- Every result above is ideal utility: an oracle projection on fixed geometry.
- Learnability is unmeasured.
- Dynamic reuse is measured only as source independence of T (T6). Geometry-change reuse is unmeasured.

**ECRO / material-coverage implications (not executed).**
- **Input side.** The candidate's input space contains ECRO's patch × bin cell input as its d = 0 case (T1). Consuming it would require
  ECRO's source encoding to produce moments instead of bin sums. Encoding cost measured here: 1.5–3 ms per source.
- **Positivity.** The higher-degree output basis is not positivity-preserving. ECRO's passivity constraints were not evaluated against
  it.
- **Materials.** Only smooth dielectrics and a Lambert control were covered. Rough dielectrics, conductors and subsurface media were
  not tested.

**Status.** Nothing is adopted, no integration is authorised and no successor is authorised. The owner decides at this boundary.

## 8 Reproducibility

- **Code and protocols.** `experiments/ecro_cl122` at `26b9e57c` (Stage A) and `4a481985` (Stage B). Protocol sha256 values are in the
  header; every code file's sha256 is inside the protocols.
- **Run.**
  - Stage A: `bash experiments/ecro_cl122/chain122.sh results/cl122/primary`.
  - Stage B: `bash experiments/ecro_cl122/chainb122.sh results/cl122/primary`.
  - Launch each detached through Windows Start-Process of Git Bash. Both are resumable per object; if a chain is lost, remove
    `chain.lockdir` and relaunch.
- **Inputs.** WL121 held-out references, queries, Gstar and R arms, copied from LabServer69 `~/rest_rc121/primary` (kept there).
- **Seeds.** Stage A uses `eval121.seed121` (construction seed `cons/<obj>/<level>/<A|B>`); Stage B uses `stageb122.seedB`.
- **Environment.** Local RTX 5080 16 GB (driver 610.88); Python `external/8dna26/.venv-cu128` (chain default `PY`). Construction
  accumulates K and the Gram in float64 per input-cell chunk and stores the T blocks in float32; application accumulates in float64.
- **Outputs.** `results/cl122/primary`: table.json, verdicts.json, tableB.json, verdictsB.json, tests/tests.json, testsB.json, figs/,
  obj/, B/, chain logs, smi.log, post/. Review copies are in `evaluation/122/`.
