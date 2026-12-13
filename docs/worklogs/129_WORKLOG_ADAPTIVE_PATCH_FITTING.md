# Worklog — WL129 Adaptive Patch Fitting: persistent spatial carrier and budget-controlled geometric coupling (2026-12-13)

`ecro_lr3_adapter` · LabServer69 (RTX 3090, shared with the TransGI session) · regular numbered batch

## Question

At a fixed patch count, ray budget and angular layout, does allocating the spatial support of the ECRO carrier adaptively (A1) reduce coupling error compared with the historical world grid held persistently (B1)? Three hypotheses were tested separately:

- **APF-H1, adaptive spatial allocation (primary).** A1 reduces single-flight coupling error and physical-oracle transport error compared with B1 at an equal budget, while satisfying contracts C1–C5.
- **APF-H2, persistent spatial identity (required contract).** Under rigid edits, patch identity, area and frames persist in the object frame, and a fresh rebuild with conservative invalidation covers every changed relation record (C2, C7).
- **APF-H3, spatial vs relation allocation (attribution only).** Is the A1 gain larger than the gain from changing only the placement of the relation rays on the B1 support (R-Control)?

**Not in scope** (brief):
- a new or retrained generator;
- OWN changes;
- an H1 / H2 implementation;
- dielectric transport;
- incremental global state;
- production selective invalidation;
- dynamic repartitioning;
- non-rigid support;
- more angular bins;
- unaccounted rays;
- held-out-tuned allocation;
- reopening BMW27 static fidelity;
- runtime-gain claims.

Generator training and full learned inference are NOT_RUN by design. No successor is authorised.

## Sessions and provenance

- **Placement.** The owner placed the whole batch on LabServer69. The 3090 is shared with the TransGI session.
  - ReST-GI has priority. `/tmp/transgi_yield` was held while WL129 ran.
  - After the probe, at the TransGI session's request (07:05Z), the two projects ran concurrently: TransGI one job ≤ ~12 GB, WL129 ≤ ~11 GB.
  - All WL129 timings are therefore contended and descriptive only.
- **Workflow.** The owner asked for multi-agent orchestration only when truly necessary; none was used.
- **Design.** [ADAPTIVE_SPATIAL_CARRIER_WL129.md](../plans/ADAPTIVE_SPATIAL_CARRIER_WL129.md) (arms, the A1 rule, contracts C1–C7, modules).
- **Protocol.** `experiments/ecro_apf129/protocol/apf129.json` (`apf129_v1`) plus `apf129_amendment1.json` and `apf129_amendment2.json`.
- **Code.** `experiments/ecro_apf129/`.

## Frozen design (summary; the protocol is authoritative)

- **Arms.** All arms use identical N_P per case, K = 512 relation rays per patch (64 bins × κ 8, shared offset table, seed 86001), 64 angular bins and identical downstream operators.
  - **B0:** historical `mesh102` world grid (object, 6-way class, 25 cm world cell).
  - **B1:** the B0 partition of the T0 geometry held in the object frame.
  - **A1:** adaptive object-local partition fitted once at T0 at exactly the B1 patch count.
  - **R-Control:** the B1 support with only the relation-ray placement changed (iid / S / A / SA).
- **A1 rule.** Per-object greedy top-down binary partition to exactly N_B1. Each split maximises the reduction of

  e(R) = Σ a w |x − x̄_w|² + μ Σ a |n − n̄_a|²,

  where w = Σ_sides clip(ℓ, ℓ_min, ℓ_max)^(−p) and ℓ is the harmonic mean of 32 cosine-ray hit distances, computed on the T0 geometry (geometric, radiance-independent).
  - **Candidate splits:** 3 object axes plus the weighted principal plane, and one normal-space split.
  - **Cone admissibility:** 54.7356°.
  - **Sampler:** a tessellation-independent dominant-axis lattice with canonical order and 1e-9 tie handling.
  - **Frozen configuration:**

    | Parameter | Value |
    |---|---|
    | μ | 1 |
    | ℓ_min | 0.05 |
    | ℓ_max | 4 |
    | p | 0.5 |
    | samples per patch | 256 |
    | seed | 129001 |
- **Split.**
  - Development: D1 / D2 only, used for debugging and for the (p, ℓ_min) calibration.
  - Held out: H1 / H2 / H3 synthetic, BMW27 smooth NoGlass and LR3.
  - Tessellation families: plane / boundary / fold.
- **Module E** (all held-out cases).
  - Measured quantity: single-flight E1 at 4,096 area-uniform query points, read out in the query frame (64 bins), against a path-traced reference with R = 1,024 rays per query bin, under common random numbers across arms.
  - Decomposition: relation (native − dense, κ_dense 512) / readout (dense − projected reference, S 512) / projection.
  - Fields: diffuse, lobe, physical (Balance MIS for area lights, NEE for delta lights; **primary**) and four spots.
  - Statistics: paired query bootstrap (2,000 resamples).
  - Case outcome (A1 vs B1, physical field):
    - IMPROVE if ratio ≤ 0.95 and the CI is below 1;
    - DEGRADE if ratio ≥ 1.05 and the CI is above 1;
    - otherwise EQUIVALENT.
- **Module F** (BMW27 only).
  - Pipeline: the frozen WL118K-S pipeline (WL118J Balance-MIS tables, 4 × 512 proposals per slot, seeds 1973000000 + r; WL118K camera readout) for cameras 0 / 2 / 3, against the retained partition-independent WL118K-S references.
  - Primary measure: full region, scale 4.
  - Outcome: IMPROVE if d < −2s, DEGRADE if d > 2s.
  - Authentication: the B1 tables and readouts must equal the WL118K-S files bit for bit.
  - LR3 Module F is NOT_RUN by design: there is no qualified LR3 MIS camera pipeline.
- **Module G.** Edit sequences per case: translations, rotations, consecutive edits, near contact, occlusion, return to T0; BMW27 uses a wheel group. At every pose:
  - posed-geometry check (plane distance ≤ 1e-5 m, barycentric excess ≤ 1e-5);
  - frame transport ≤ 1e-6;
  - area identity;
  - GPU / CPU lookup agreement ≥ 0.9999;
  - fresh relation rebuild with changes classified by T0 class;
  - conservative invalidation (mover endpoints plus segments meeting the T0 / T1 mover AABBs padded by 1 mm), whose coverage of changed records must be 1;
  - return to T0 bitwise;
  - B0 re-partition (patch count, stationary id shifts) reported as the motivating control.
- **Module H (C3).** Families plane / boundary / fold × levels 1, 2, 3, 4, 5, 8 × patterns regular / alternate / jitter. C3 passes if the A1 area-weighted best-match IoU against the level-1 regular member is ≥ 0.80 for every plane and boundary member.
- **Verdict mapping** (`acceptance` in the protocol):
  - **APF-H1:**
    - CONTRACT_FAILED if A1 fails C1, C4, C5 or the cone on any held-out case;
    - SUPPORTED needs Module E IMPROVE on BMW27 and LR3 and on ≥ 2 of H1–H3, no DEGRADE, Module F IMPROVE on ≥ 2 cameras and none DEGRADE, and C3 PASS;
    - NOT_SUPPORTED if Module E is DEGRADE on BMW27 or LR3, or if Module E IMPROVEs on neither and Module F IMPROVEs on fewer than 2 cameras;
    - otherwise INCONCLUSIVE.
  - **APF-H2:** SUPPORTED only if every Module G check passes for B1 and A1 on every step of every case; otherwise CONTRACT_FAILED.
  - **APF-H3:**
    - SUPPORTED if gain_A1 > 0 and gain_A1 − gain_R-SA > 0, both with CIs excluding 0, on BMW27 and LR3;
    - NOT_SUPPORTED if gain_R-SA − gain_A1 > 0 with the CI excluding 0 on both;
    - otherwise INCONCLUSIVE.

## Pre-freeze record (development, calibration and exposures)

All of this happened before the freeze commit `3a3abb67`.

1. **Stage A on the held-out scenes** (geometry and relation statistics only; no radiance computed).
   - B0 reproduces the historical patch counts: BMW27 19,882 and LR3 8,051.
   - B1 tables and relation equal B0 bitwise.
   - B1 GPU / CPU lookup agreement is 1.0.
   - B0 relation miss rate: 28.1 % (BMW27), 37.9 % (LR3). Hits without a patch (back faces of one-sided surfaces): 11.8 % / 0.8 %.
   - A B0 translation of a single object re-partitions it: on BMW27 the floor moved by 1 cm goes from 4,608 to 4,672 patches.
2. **A1 construction timing probe** (BMW27 and LR3; timings and counts only, no allocation statistics read).
3. **First development allocation (D1 / D2).** In 1 % of the A1 patches the mean cosine to the patch normal was ≈ 0: A1 had merged the opposite faces of thin boxes. Fix: the cone admissibility constraint (54.7356°, B0's class bound).
4. **Development calibration v1** (area-CDF sampler; rule fixed before the run). Selected ell_power 0.5 and ell_min 0.05.
5. **Pipeline smoke on D1, including Module H.** The smoke ran Module H on the held-out tessellation family with the CDF sampler and was stopped after six rows. A1 best-match IoU:

   | Member | regular | jitter |
   |---|---|---|
   | plane level 1 | 1.0 | 1.0 |
   | plane level 2 | 0.769 | 0.828 |
   | boundary level 1 | 1.0 | 1.0 |

   This exposed that the CDF sampler made A1 depend on the triangulation, which violates C3.
6. **Sampler fix.** The sampler was replaced by a tessellation-independent dominant-axis lattice with a canonical sample order and deterministic tie handling. Identical partitions within the families were verified by a CPU check with a synthetic coupling length.
7. **Calibration rerun** with the lattice sampler: same rule, same selection. Mean Physical total L1 on D1 / D2: A1 0.1422 vs B1 0.1439. The p 0 diagnostic was 0.1451, and p 2 gave 0.163–0.189.
8. **Fresh C3 members.** Module H levels 3 and 5 were added so that part of the C3 evidence uses never-evaluated tessellations.
9. **Two execution fixes before the freeze, both found in the D1 smoke:**
   - The cross-arm reference equality check was relaxed from bitwise to a relative 1e-9 tolerance. The arms differ by float64 atomic summation order (maximum 4e-16).
   - Invalidation coverage is defined as 1 when no relation record changes. Before the fix, a return-to-T0 step reported 0/0 as 0.

## Execution (2026-12-13, LabServer69)

- **Chain.** `chain129.sh`:
  - Phase P (probe): carriers, contracts (5 cases), Module E on BMW27, then a hold.
  - Phase M (main): the remaining Module E cases, Module F, Module G, Module H, visualisation, analysis.

  Each stage is skipped if its output exists, and a failed stage stops the chain. The carrier and contract stages completed (05:30–05:41Z).
- **Probe failure.** E_bmw (full scale) failed after ~20 min of CPU-bound running (~5 % GPU) with a Dr.Jit fatal `CUDA_ERROR_ILLEGAL_ADDRESS` and no traceback. A full-scale debug-mode rerun localised it to the B1 projection: an OptiX validation error, "attempted to execute a shader that is not part of the pipeline". A reduced debug run (Q 256, R 16, S 4) showed no out-of-bounds access. This led to Amendment 1.

### Amendment 1 — execution fix (`1dfb50f7`, `69c07a73`; `apf129_amendment1.json`)

- **Cause.** Per-launch Python scalars were passed as Dr.Jit literals, which are baked into the kernel source:
  - PCG32 seed offsets;
  - the chunk start and length;
  - the half offset.

  Every launch therefore compiled a new kernel and OptiX pipeline. Verified: 5 launches give 5 cache misses with literals, and 1 miss plus 4 hits with `dr.opaque`.
- **Fix.** `dr.opaque(...)` in `eval129.reference / project / relation` and `ctx129.coupling_length`, with the same values.
- **Equivalence.** D1 Module E against the pre-amendment smoke: all 168 per-query arrays agree to 1.6e-15 relative (float64 atomic order). A1 reference time per spot field dropped from 30–33 s to 0.48 s.
- **Determinism check.** The BMW27 A1 rebuilt from scratch by the diagnostic equals the frozen carrier bitwise.
- **Probe after the fix.** E_bmw ran in 13 min with 2.3 GB peak GPU memory and a mean GPU utilisation of 2.8 % (single-thread Python tracing).
  - Cross-arm reference CRN maximum relative difference: 2.8e-16.
  - Queries without a patch: 0.
- **Scheduling.** The main phase ran as three concurrent groups (`chain129m.sh`):
  1. E (LR3, H1–H3), then H;
  2. F;
  3. G.

  Fixture PLY writes were made atomic. Stages, arguments and outputs are unchanged.

### Amendment 2 — projected-lookup side test (`f3efced8`; `apf129_amendment2.json`)

Disclosed: this was found **after** the Module E results of all five held-out cases had been read.

- **Defect.** `eval129.reference` evaluated the projected reference C_ref[P f] through a patch lookup on the surface interaction returned by `surface_ref`. That interaction has its normal flipped toward the ray origin, so `patch_of`'s side test was always "front": back-side hits on two-sided objects read the front patch's table, in a bin below that patch's surface.
- **How it was found.** In the numeric sanity review, LR3 (91 % of its area two-sided, against 5 % on BMW27) had readout and projection components of 0.99–1.09 for the directional fields, while the total error was 0.2–0.4.
- **What it affects.** Only the readout and projection arrays (Module E at T0, and Module E inside Module G).
- **What it does not affect.** The reference, its noise, the native / dense / R-Control relation errors, total errors, bias, every input of the APF-H1 / H3 mapping, Module F, Module H, the contracts and every Module G geometry, lookup and coverage check.
- **Fix.** `surface_ref(..., return_front=True)` returns the unflipped side test, and the lookup is called with `select(front0, −w, w)`.
- **Gates:**
  - D1 (passed): every array that does not read C_ref[P f] is equal to 1.2e-15.
  - Reduced LR3 run (passed): physical readout / projection 0.16 / 0.19 and lobe 0.17 / 0.38, all below 0.5.
  - After the rerun, the equality gate (< 1e-12 relative) **passed** for H1, H2, H3 and for the Module E arrays inside G_lr3 (`a2_gate_G_E_lr3_cushion_translate_s1`). It **failed** for BMW27 (maximum 1.07e-4 of the array maximum) and LR3 (3.1e-4).
    - G_bmw had not reached its Module E pose before it was stopped, so it has no pre-fix arrays to compare.
    - The failing gate stopped `chain129a2.sh` before visualisation and analysis. A continuation chain (`chain129a2b.sh`; same commands and gates, gate failures recorded rather than stopping) then ran the remaining gates, the visualisation and the analysis.
  - **Measurement (post hoc attribution of the gate failures).**
    - The differing arrays are confined to the physical field on LR3, and to the physical and lobe fields on BMW27. The diffuse and spot fields are equal to < 1e-12.
    - They include the path-traced reference `ref_q` itself (BMW27 1.7e-7, LR3 1.3e-5 of the maximum), which Amendment 2 does not touch.
    - The largest single difference is one BMW27 query (3995) whose A1 relation value changes by 0.19 %. All other differences are ≤ 4e-6 of the maximum on BMW27.
    - So the two processes (Amendment 1 run and Amendment 2 rerun) differ at floating-point level on the two large scenes, independently of the fix. This is the same class of cross-process non-reproducibility that Module F found for the WL118K-S table build. Its cause is not attributed. A possible source is a near-tie hit resolved differently by a rebuilt acceleration structure, but this was not tested.
    - Effect on reported values: the summary totals and relation errors of every field and arm differ by ≤ 2.8e-7 (BMW27) and ≤ 1.8e-6 (LR3) relative. The analysis reads the rerun (`results/E`); no frozen verdict input moves across a threshold.
  - G_lr3's JSON before and after the fix differs only in the readout and projection fields of its Module E pose. Every geometry, lookup, relation and coverage value is identical. The pre-fix outputs are kept under `results/E_preA2` and `results/G_preA2`.
- **Module G timing.** G_bmw was stopped by hand when the defect was found; G_lr3 had completed. Module G was rerun in full.

## Results

### Contracts (held-out carriers; `contracts_<case>.json`)

| case | N_P | A1 C1 | A1 C4 | A1 cone | C5 | B1 C1 | objects refined / coarsened | B1 key bytes | A1 tree bytes |
|---|---|---|---|---|---|---|---|---|---|
| BMW27 | 19,882 | pass | pass | pass (54.68°) | pass | **fail** (18 / 3.5 M round-trip) | 42 / 83 | 5.76 MB | 3.88 MB |
| LR3 | 8,051 | pass | pass | pass (54.73°) | pass | pass | 11 / 13 | 4.16 MB | 2.34 MB |
| H1 | 1,316 | pass | pass | pass | pass | pass | 2 / 9 | | |
| H2 | 1,412 | **fail** | pass | pass | pass | pass | 2 / 8 | | |
| H3 | 1,416 | **fail** | pass | pass | pass | pass | 4 / 4 | | |

- **Why H2 and H3 fail C1.** The frozen C1 conjunction requires exactly 0 disagreements between the GPU lookup and the CPU reference over 2^20 rays. A1 has 2 (H2) and 1 (H3). Coverage, area identities and the CPU round trip pass.
- **Measurement (post hoc attribution, `diagC1_129.py`, `results/diagC1.json`).**
  - All 3 disagreeing hits lie on split triangles, 12–66 nm from an A1 spatial split plane.
  - Repeating the CPU traversal in float32 reproduces the GPU patch exactly in all 3 cases.
  - The GPU compares x·a ≥ b in float32 and the CPU reference in float64.
  - This is a boundary-precision tie of the lookup, not a support gap. The frozen verdict input is unchanged.
- **Historical defect.** B1's C1 failure on BMW27 (18 piece-interior round-trip disagreements in 3.5 M points) is a known B0 property and is not part of the APF-H1 mapping.

### Module E (primary field: physical; relative L1; Amendment-2 rerun)

| case | ref. noise | B1 | A1 | A1 / B1 [95 % CI] | outcome | R-SA | gain A1 [CI] | gain R-SA | gain A1 − gain R-SA [CI] |
|---|---|---|---|---|---|---|---|---|---|
| BMW27 | 0.040 | 0.279 | 0.285 | 1.019 [0.999, 1.039] | EQUIVALENT | 0.251 | −0.0052 [−0.0105, 0.0001] | 0.028 | [−0.0386, −0.0279] |
| LR3 | 0.047 | 0.206 | 0.205 | 0.996 [0.975, 1.016] | EQUIVALENT | 0.176 | 0.0007 [−0.0036, 0.0052] | 0.029 | [−0.0330, −0.0241] |
| H1 | 0.015 | 0.146 | 0.144 | 0.984 [0.971, 0.998] | EQUIVALENT | 0.122 | 0.0023 [0.0005, 0.0043] | 0.024 | [−0.0239, −0.0195] |
| H2 | 0.015 | 0.155 | 0.154 | 0.995 [0.977, 1.012] | EQUIVALENT | 0.129 | 0.0008 [−0.0018, 0.0034] | 0.026 | [−0.0281, −0.0222] |
| H3 | 0.017 | 0.163 | 0.163 | 1.000 [0.990, 1.010] | EQUIVALENT | 0.137 | 0.0000 [−0.0015, 0.0017] | 0.027 | [−0.0283, −0.0249] |

Gains are fractions of the summed reference.

- **R-Control, all cases, total ratio to B1.**
  - iid: 1.03–1.05.
  - S: 1.02–1.05.
  - A: 0.84–0.89.
  - SA: 0.83–0.90.

  Only the angular stratification of the relation rays reduces error.
- **Other fields (A1 / B1, same rule, descriptive).**
  - BMW27: diffuse 0.882, lobe 0.922 and spot1 0.836 are IMPROVE; the other spots are EQUIVALENT.
  - LR3: diffuse 0.941 is IMPROVE; spot0 1.208 is DEGRADE.
  - H1: spot3 0.868 is IMPROVE.
  - H2: spots 0, 2 and 3 (1.05–1.10) are DEGRADE.
  - H3: spot0 0.949 is IMPROVE; spot3 1.084 is DEGRADE.
- **Decomposition (physical, after Amendment 2), B1 / A1.**

  | case | relation | readout | projection |
  |---|---|---|---|
  | BMW27 | 0.214 / 0.224 | 0.133 / 0.138 | 0.082 / 0.073 |
  | LR3 | 0.155 / 0.156 | 0.105 / 0.102 | 0.058 / 0.059 |
  | H1 | 0.119 / 0.119 | 0.073 / 0.072 | 0.016 / 0.018 |
  | H2 | 0.121 / 0.122 | 0.077 / 0.080 | 0.030 / 0.029 |
  | H3 | 0.134 / 0.134 | 0.083 / 0.085 | 0.021 / 0.021 |

  The relation term is the largest component in every case.
- **Relation misses or rays without a patch.**
  - BMW27: B1 39.9 %, A1 36.6 %.
  - LR3: B1 38.7 %, A1 36.7 %.
  - Synthetic cases: 1.1–4.7 %. There A1 is higher than B1, because the cone admits mixed normals, so more relation rays are rejected below the piece.

### Module F (BMW27 smooth opaque; `F_bmw.json`)

| camera | B1 rel L1 (scale 4) | A1 | d = A1 − B1 | s | outcome |
|---|---|---|---|---|---|
| 0 | 0.293 | 0.249 | −0.044 | 0.099 | EQUIVALENT |
| 2 | 0.346 | 0.282 | −0.064 | 0.144 | EQUIVALENT |
| 3 | 0.207 | 0.204 | −0.003 | 0.090 | EQUIVALENT |

- **Other scales.** A1 is lower than B1 at scales 1 and 16 on cameras 0 and 2 as well (scale 16: 0.241 → 0.190 and 0.307 → 0.245). On camera 3 the two arms are equal to ≤ 0.004.
- **Uncertainty.** The frozen s combines the reference, table and readout standard errors. |d| is 0.44 s (camera 0), 0.44 s (camera 2) and 0.03 s (camera 3); the IMPROVE threshold is |d| > 2 s.
- **Empty slots per table.** B1 729–746, A1 56–65.
- **Table build cost.** 200–205 s for each arm.
- **Authentication: NOT MET.** The B1 tables and readouts do not equal the WL118K-S files bit for bit (0 of 4 tables, 0 of 12 readouts).
  - What does match: slot counts are identical, 88 % of the native values differ by at most 0.36 % of the maximum value, totals agree to ≤ 6e-6, and the camera metrics agree with the WL118K-S log to ≈ 1e-3 (0.293 / 0.345 / 0.207 at scale 4).
  - **Measurement (post hoc attribution).**
    - `diagF129.py`: all 23 B1 table arrays equal the historical `mesh102` arrays bitwise.
    - `diagF2_129.py`: in one process, the historical context and the WL129 B1 context give bitwise-identical `patch_of`, patch sampling and one full Balance-MIS launch (2^20 lookups; 5.1 M lanes).
    - `diagF3_129.py`: the **historical** pipeline, rerun today, reproduces neither the retained WL118K-S `table_0` nor the WL129 B1 `table_0`. Counts are equal, but 26 % of the slots differ in value from each.
  - **Conclusion.** The WL118K-S table build is not bitwise reproducible across processes, so the frozen authentication could not be met by the historical pipeline itself. The B1 carrier and context are bitwise equivalent to the historical ones within a process.

### Module G (rigid edits; Amendment-2 rerun)

Files: `G_<case>.json`. Bold entries fail the frozen check (coverage 1; posed barycentric excess ≤ 1e-5).

| case | edit, step | op | changed % B1 / A1 | invalidated % B1 / A1 | coverage B1 / A1 (uncovered) | max barycentric excess | B0 stationary id shift |
|---|---|---|---|---|---|---|---|
| BMW27 | wheel_lift 0 (Module E pose) | translate (0, 0.05, 0) m | 0.53 / 0.62 | 3.29 / 3.82 | **0.99994 (3) / 0.99997 (2)** | **7.1e-04** | 9,379 |
| BMW27 | wheel_lift 1 | translate (0, 0.1, 0) m | 1.03 / 1.20 | 3.39 / 3.89 | **0.99997 (3) / 0.99998 (2)** | **9.4e-04** | 9,378 |
| BMW27 | wheel_lift 2 | translate (0, -0.15, 0) m | 0.00 / 0.00 | 3.24 / 3.77 | 1 / 1 | **1.1e-05** | 2,505 |
| LR3 | cushion_translate 0 | translate (0.1, 0, 0) m | 0.66 / 0.62 | 2.58 / 2.05 | 1 / 1 | **2.4e-05** | 7,041 |
| LR3 | cushion_translate 1 (Module E pose) | translate (0.2, 0, 0) m | 1.37 / 1.16 | 2.84 / 2.36 | **1 / 0.99998 (1)** | **1.2e-05** | 7,041 |
| LR3 | cushion_translate 2 | translate (-0.3, 0, 0) m | 0.00 / 0.00 | 2.27 / 1.70 | 1 / 1 | 7.3e-09 | 3,691 |
| LR3 | vase_rotate 0 | rotate 45° | 0.14 / 0.79 | 0.32 / 2.08 | **0.84466 (898) / 0.96981 (981)** | **2.7e-05** | 3,732 |
| LR3 | vase_rotate 1 | rotate -45° | 0.00 / 0.00 | 0.32 / 2.08 | 1 / 1 | 7.3e-09 | 3,732 |
| LR3 | sofa_consecutive 0 | translate (0, 0, 0.05) m | 2.48 / 2.82 | 13.88 / 14.54 | **0.99999 (1) / 1** | **2.5e-04** | 7,143 |
| LR3 | sofa_consecutive 1 | rotate 10° | 6.09 / 6.77 | 16.64 / 17.42 | **0.99828 (431) / 0.99808 (536)** | **1.3e-03** | 7,143 |
| LR3 | sofa_consecutive 2 | translate (0.05, 0, 0) m | 6.02 / 6.68 | 16.62 / 17.38 | **0.99823 (439) / 0.99801 (547)** | **1.8e-03** | 7,143 |
| LR3 | sofa_consecutive 3 | identity | 0.00 / 0.00 | 13.78 / 14.43 | 1 / 1 | 7.3e-09 | 3,742 |
| H1 | stool_translate 0 (Module E pose) | translate (0.1, 0, 0) m | 1.74 / 1.44 | 4.00 / 3.27 | 1 / 1 | 1.2e-07 | 22 |
| H1 | stool_translate 1 | translate (0.2, 0, 0) m | 3.70 / 3.16 | 4.42 / 3.68 | 1 / 1 | 6.0e-08 | 22 |
| H1 | stool_translate 2 | translate (-0.3, 0, 0) m | 0.00 / 0.00 | 3.79 / 3.05 | 1 / 1 | 1.6e-15 | 6 |
| H1 | mirror_rotate 0 | rotate 30° | 0.19 / 0.18 | 0.20 / 0.19 | 1 / 1 | 3.1e-07 | 98 |
| H1 | mirror_rotate 1 | rotate -30° | 0.00 / 0.00 | 0.20 / 0.19 | 1 / 1 | 1.8e-15 | 5 |
| H1 | stool_consecutive 0 | translate (0, 0, 0.15) m | 2.45 / 2.08 | 4.11 / 3.37 | 1 / 1 | 1.2e-07 | 22 |
| H1 | stool_consecutive 1 | rotate 20° | 3.48 / 2.89 | 4.44 / 3.69 | 1 / 1 | 1.9e-07 | 22 |
| H1 | stool_consecutive 2 | translate (-0.1, 0, 0.05) m | 3.71 / 3.14 | 4.59 / 3.83 | 1 / 1 | 1.8e-07 | 22 |
| H1 | stool_consecutive 3 | identity | 0.00 / 0.00 | 3.79 / 3.05 | 1 / 1 | 1.6e-15 | 6 |
| H2 | block_near_contact 0 (Module E pose) | translate (0, -0.009, 0) m | 0.34 / 0.29 | 4.18 / 3.15 | 1 / 1 | 2.5e-08 | 0 |
| H2 | block_near_contact 1 | translate (0, 0.009, 0) m | 0.00 / 0.00 | 4.02 / 2.88 | 1 / 1 | 2.0e-14 | 0 |
| H2 | tbox_away_back 0 | translate (-0.1, 0, 0.1) m | 4.79 / 3.36 | 7.91 / 5.82 | 1 / 1 | 2.6e-07 | 126 |
| H2 | tbox_away_back 1 | translate (0.1, 0, -0.1) m | 0.00 / 0.00 | 7.51 / 5.37 | 1 / 1 | 2.0e-14 | 0 |
| H3 | blocker_occlusion 0 (Module E pose) | translate (0, 0, 0.6) m | 6.73 / 4.27 | 6.87 / 4.36 | 1 / 1 | 7.9e-08 | 76 |
| H3 | blocker_occlusion 1 | translate (0, 0, 0.6) m | 7.06 / 4.58 | 7.12 / 4.62 | 1 / 1 | 4.0e-08 | 76 |
| H3 | blocker_occlusion 2 | translate (0, 0, -1.2) m | 0.00 / 0.00 | 5.85 / 3.34 | 1 / 1 | 2.2e-15 | 60 |

- **Checks that pass on every step of every case, for both arms:**
  - posed plane distance ≤ 1.2e-7 m;
  - frame transport error 0;
  - area identity;
  - GPU / CPU lookup agreement 1.0 (262,144 rays per pose);
  - return to T0: the identity and reversal steps reproduce the T0 relation records bitwise (0 changed).
- **Coverage of changed relation records by conservative invalidation.**
  - It is 1 on every step of H1–H3.
  - It is below 1 on BMW27 (both arms, steps 0–1: 2–3 records) and on LR3 (B1 4 steps, A1 4 steps). The worst is vase_rotate 0: B1 898 uncovered, A1 981.
- **Measurement (post hoc attribution, `diagG129.py`; `results/diagG_vase.json`, `results/diagG_sofa.json`, `results/diagG_bmw.json`).**
  - Every uncovered record (LR3: 898–981 per affected step; BMW27: 2–3) is a boundary_tie: the T0 and T1 rays end at the same point (< 1e-4 m), but the receiver patch, bin or validity label differs.
  - These records fall outside the frozen rule (mover endpoints plus segments meeting the padded mover boxes).
  - Why the label of a coincident endpoint changes is not attributed further.
- **Posed barycentric excess.** It exceeds 1e-5 on every moved pose of BMW27 and LR3 (up to 1.8e-3 on the sofa), and on BMW27's B1 return step (1.1e-5).
  - The posed plane distance on the same poses is ≤ 1.2e-7 m.
  - On H1–H3 (regular triangles) it is ≤ 3.1e-7.
  - The sofa mesh contains slivers: minimum edge 47 µm, median 1.1 mm (`diagG_sofa.json`). The diagnostic did not record which triangle carries the maximum excess. A float32 barycentric precision effect on such triangles is consistent with the data but not attributed (post hoc).
- **Persistent identity vs B0.** B1 and A1 keep N_P and every patch identity on every step. B0 re-partitions the posed scene:
  - N_P changes on 16 of 28 steps.
  - The number of stationary patches that change id is 2,505–9,379 on BMW27, 3,691–7,143 on LR3 and 0–126 on H1–H3.
  - On BMW27, LR3 and H1 this includes the return steps.
- **Module E at the edited pose (physical, A1 / B1).** BMW27 1.019, LR3 0.996, H1 0.985, H2 0.996, H3 0.999. These match the T0 values to ≤ 0.001.

### Module H (C3; `H.json`)

| family | members | A1 min IoU | B1 min IoU | A1 patches on the family | B1 patches on the family |
|---|---|---|---|---|---|
| plane | 18 | 1.0 | 1.0 | 64 | 48 |
| boundary | 18 | 1.0 | 1.0 | 24 | 28 |
| fold | 18 | 1.0 | 1.0 | 16 | 20 |

- C3 **PASS**. Every member, including the never-evaluated levels 3 and 5, gives the identical A1 partition of the physical surface.
- B1 also gives the identical partition on every member (min IoU 1.0).

### Resources and measured costs (LabServer69, contended; descriptive only)

- **Equal across arms (C5).** N_P; N_R = N_P × 512 rays (BMW27 10.18 M, LR3 4.12 M); N_F = N_P × 192 floats.
- **Partition metadata.** B1 key tables vs A1 tree: BMW27 5.76 vs 3.88 MB; LR3 4.16 vs 2.34 MB.
- **A1 construction (load + build).**
  - BMW27: 252 s (16,611 splits, depth 16).
  - LR3: 88 s (4,227 splits, depth 13).
  - H1–H3: 9–10 s.

  For comparison, the B1 (B0 grid) build takes 73 s on BMW27 and 31 s on LR3.
- **Module E BMW27 relation batch** (7 tables): B1 59 s, A1 40 s.
- **Projection** (9 fields, 512 samples): B1 175 s, A1 192 s.
- **Module F table build.** 200–205 s per table for both arms.
- **Peak GPU memory.** 2.3 GB per WL129 process.

## Reviewer package (`evaluation/129`)

`index.html`, `index.pdf` and `manifest.json` (sha256 of every file and the provenance of every copied result).

Figures:
- patch-support images for B1 and A1 on every case and camera;
- Module E total error by arm;
- A1 / B1 ratio by field with CIs;
- error components;
- allocation statistics;
- Module F camera errors;
- Module F error maps on one absolute scale.

Tables cover verdicts, Module E, contracts, Module G, Module H and costs. The package is presentation only; no decision reads it.

## FINAL REPORT

### Implementation Fact

- The batch compares four carriers at an equal budget on every held-out case: B0 (historical world grid, re-partitioned per pose), B1 (the B0 partition held in the object frame), A1 (adaptive object-local partition fitted once at T0) and R-Control (B1 with only the relation-ray placement changed).
  - Equal budget: N_P per case, N_R = N_P × 512 relation rays, N_F = N_P × 64 bins × 3 channels, 64 angular bins and identical downstream operators.
- A1 is a geometric, radiance-independent binary partition built at T0 and never refitted. Its development calibration used D1 / D2 only.
- Modules E (5 held-out cases), F (BMW27, 3 cameras), G (5 cases, rigid edit sequences), H (54 tessellation members) and the economics measurements ran on LabServer69.
- Two execution amendments, both disclosed above:
  - Amendment 1: per-launch scalars made opaque; numerically equivalent to 1.6e-15.
  - Amendment 2: the side test of the projected-reference lookup was corrected. It changes only the readout / projection components; it was found after the Module E results had been read. Its post-rerun equality gate passed on H1–H3 and G_lr3 and failed on BMW27 and LR3, through cross-process floating-point differences that also appear in the unmodified reference (≤ 1.8e-6 on any summary value). The visualisation and analysis ran in a continuation chain.
- **NOT_RUN by design:** generator training, learned inference, any H1 / H2 implementation, dielectric transport, incremental global state, selective production invalidation, dynamic repartitioning, non-rigid edits, and LR3 Module F (no qualified LR3 MIS camera pipeline).

### Measurement

- **Contracts.** A1 passes C4, C5 and the cone on every held-out case. It passes C1 on BMW27, LR3 and H1, and fails it on H2 (2 GPU / CPU lookup disagreements in 2^20 rays) and H3 (1). B1 fails C1 on BMW27 (18 in 3.5 M; historical).
- **Module E** (physical field, A1 / B1): BMW27 1.019 [0.999, 1.039], LR3 0.996 [0.975, 1.016], H1 0.984 [0.971, 0.998], H2 0.995 [0.977, 1.012], H3 1.000 [0.990, 1.010]. All five are EQUIVALENT under the frozen rule.
  - R-Control SA / B1: 0.83–0.90.
  - gain_A1 − gain_R-SA is negative with the CI excluding 0 on all five cases.
- **Module F** (BMW27, scale 4, A1 − B1): −0.044, −0.064, −0.003 on cameras 0 / 2 / 3. Each is within 2 s, so all three are EQUIVALENT. A1 has 56–65 empty slots per table, against 729–746 for B1.
  - B1 authentication against the retained WL118K-S files: NOT MET.
- **Module G.** Plane distance ≤ 1.2e-7 m, frame error 0, area identity, lookup agreement 1.0 and bitwise return to T0 hold on all 28 steps for both arms. Invalidation coverage is below 1 on BMW27 (2 steps, both arms; 2–3 records) and LR3 (B1 and A1 on 4 steps each; up to 981 records, coverage 0.845–0.99999). Posed barycentric excess exceeds 1e-5 on every moved pose of BMW27 and LR3 (up to 1.8e-3). H1–H3 pass every check. B0 changes N_P on 16 of 28 steps and the id of up to 9,379 stationary patches; B1 and A1 keep both.
- **Module H.** A1 and B1 give the identical partition on all 54 members (min IoU 1.0). C3 PASS.
- **Cost (contended).** A1 build: 252 s (BMW27) and 88 s (LR3), against 73 s and 31 s for B0. A1 tree metadata: 3.88 MB / 2.34 MB, against B1 key tables of 5.76 MB / 4.16 MB.

### Observation

- At an equal patch count, A1's physical-field single-flight error is within ±2 % of B1's on every held-out case. The relation component is the largest error term for both carriers, and A1 does not reduce it: BMW27 0.214 → 0.224, LR3 0.155 → 0.156, H1–H3 within 0.002.
- Changing only the angular stratification of the relation rays on the B1 support (R-Control A / SA) removes 10–17 % of the error. Spatial stratification alone does not (R-Control S: 1.02–1.05).
- On BMW27, A1 reduces the readout error of the diffuse and lobe fields and has fewer empty MIS table slots. The camera-level Module F differences stay inside the frozen uncertainty.
- On the spot fields A1 is better or worse than B1 depending on the case and spot: 3 IMPROVE, 5 DEGRADE and 12 EQUIVALENT of 20.
- The three A1 C1 disagreements lie 12–66 nm from a split plane, and float32 CPU traversal reproduces the GPU result. This is post hoc attribution.
- Every invalidation miss is a boundary_tie: the same endpoint, a different receiver label. Misses occur only on the two production scenes, whose movers have sub-0.1 mm triangle edges (BMW27 wheel group 27 µm, LR3 sofa 47 µm). The barycentric excess appears on the same scenes, while the plane distance stays ≤ 1.2e-7 m. Both are post hoc observations.

### Interpretation

- Within the frozen configuration, the adaptive spatial partition did not reduce the coupling or physical-oracle error measured here. The measured error budget is dominated by the relation term and the angular placement of the relation rays, which a spatial re-allocation at an equal patch count does not change.
- The contract failures are boundary-precision effects (C1: float32 vs float64 at split planes; Module G: receiver-label ties at coincident endpoints and barycentric precision on fine production meshes). The frozen mapping nevertheless classifies them as failures, and the verdicts below follow the mapping.
- B1 (B0 held in the object frame) already removes the B0 re-partitioning of stationary patches under rigid edits (B0 stationary id shifts: up to 9,379 per pose). Persistent identity does not require the adaptive rule.

### Unresolved Question

- Whether an exact (float64 or robust-predicate) GPU split-plane test removes A1's C1 disagreements without other effects is unmeasured.
- Whether a conservative invalidation rule covering same-endpoint receiver-label ties reaches coverage 1 is unmeasured.
- Why the historical WL118K-S table build is not bitwise reproducible across processes is unattributed. Candidates are atomic accumulation order and a non-deterministic launch order.
- The A1 effect on Module F for LR3 and on learned transport (generator, OWN) is unmeasured.
- Whether a different allocation objective would change the Module E outcome is untested; the frozen e(R) reads only geometry and coupling length.
- Why Module E on BMW27 and LR3 differs between processes at floating-point level (physical / lobe fields, including the reference; Amendment 2 gate record) is unattributed.

### Architecture Verdict (frozen mapping; `results/analysis/analysis.json`)

| Hypothesis | Verdict | Reason under the mapping |
|---|---|---|
| APF-H1 adaptive spatial allocation | **CONTRACT_FAILED** | A1 fails C1 on H2 and H3 (exactly 0 lookup disagreements required). Read without the contract clause, the Module E / F outcomes would map to NOT_SUPPORTED: no IMPROVE on BMW27 or LR3, and 0 of 3 Module F cameras IMPROVE. This reading is descriptive, not the verdict. |
| APF-H2 persistent spatial identity | **CONTRACT_FAILED** | Module G fails for both B1 and A1: invalidation coverage < 1 on BMW27 and LR3, and posed barycentric excess > 1e-5 on BMW27 and LR3. All other identity checks pass (lookup 1.0, frame 0, area, bitwise return); H1–H3 pass every check. |
| APF-H3 spatial vs relation allocation | **NOT_SUPPORTED** | gain_R-SA − gain_A1 > 0 with the CI excluding 0 on BMW27 and LR3 (and on H1–H3). |

Generator training and learned inference: **NOT_RUN** (by design). Nothing is adopted. No successor is authorised.

### Reproducibility

- **Branch.** `ecro_lr3_adapter`.
- **Commits.**
  - Freeze: `3a3abb67`.
  - Amendment 1: `1dfb50f7`, `69c07a73`.
  - Amendment 2: `f3efced8`.
  - Close-out: this commit (continuation chain `chain129a2b.sh`; post hoc diagnostics `diagC1_129.py`, `diagF129.py`, `diagF2_129.py`, `diagF3_129.py`, `diagG129.py`; reviewer package `package129.py`; this worklog; `evaluation/129`).
- **Environment (LabServer69).**
  - Mitsuba 3.8.0 / Dr.Jit 1.3.1 (`~/rest_dyn101/external/mi_3.8.0`) in `~/NeuralShaderDemo/external/8dna26/.venv`.
  - `LD_LIBRARY_PATH` includes `~/toolchains/xb69_gcc11/lib`.
  - RTX 3090, shared with the TransGI session.
- **Seeds.**
  - A1: 129001.
  - Relation offsets: 86001.
  - Module E: case offset 1000 × case index, plus the per-launch offset.
  - Bootstrap: 129800 (2,000 resamples).
  - Module F: 1973000000 + r.
- **Commands.**
  - `chain129.sh`: phase P.
  - `chain129m.sh`: main phase.
  - `chain129a2.sh`: Amendment 2 verification and rerun; it stopped at `a2_gate_E_bmw`.
  - `chain129a2b.sh`: the remaining equality gates (recorded), visualisation and analysis.
  - Each stage is `run129.sh <stage> <script> <out> <case>`.
  - Post hoc diagnostics: `diagC1_129.py <out.json> <case>...`, `diagF129.py <out.json>`, `diagF2_129.py <out.json>`, `diagF3_129.py <out.json>`, `diagG129.py <out.json> <case> <edit> <step>...`.
  - Package (local): `python package129.py results/apf129 evaluation/129`.
- **Artifacts.**
  - Raw outputs on LabServer69: `~/rest_apf129/results/`, including `E_preA2/` and `G_preA2/`.
  - Local mirror: `results/apf129/` (gitignored).
  - Reviewer package: `evaluation/129/` (manifest with sha256).
