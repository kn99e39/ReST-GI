# Worklog — WL116 (Denoise_Reconstructor): ECRO-aware Transport Correspondence and Boundary Reconstruction (2026-12-03)

Branch `Denoise_Reconstructor`. Numbering is branch-local; Main's (`ecro_lr3_adapter`) WL116 is unrelated. This is a regular numbered batch (owner brief, 2026-12-03) because it tests a new mechanism: transport correspondence in adaptive filtering.

- **Protocol:** `experiments/ecro_rep116/protocol/rep116.json`.
- **Code:** `experiments/ecro_rep116/`.
- **Reviewer package:** [evaluation/116](../../evaluation/116/README.md).
- **Host:** the Main workstation RTX 5080, as in WL114 and WL115 (owner confirmed "Main 써").

## Summary

**Question.** Can ECRO's structured transport information improve boundary reconstruction by deciding which observations may exchange radiance, beyond ordinary surface and material correspondence?

**What was built.** A transport-compatibility kernel modulation (TCK) on WL115's U.
- Per-pixel descriptor fields add a Gaussian-overlap relation to the CT-AK kernel logits, weighted by a learned β ≥ 0 per pass and component. The softmax is unchanged, so kernels stay normalized and β = 0 gives U exactly.
- The ECRO descriptor R1 is the learned representation's readout at the primary vertex toward the camera, a prediction of E2 + HIGH. It is never added to the output.
- Controls:
  - G: generic BSDF-free direct irradiance, edir;
  - T: edir + R1;
  - D: edir + R1 with deranged correspondence.
- Each arm has 6 paired training realizations on the SSS fixture (CAR1) and, trained separately, on LR3.

**Answer.**
- **The mechanism works.** T clearly improves reconstruction and preserves quality: T / U transport_boundary MSE 0.817 [0.789, 0.847], primary RMSE 0.865 [0.840, 0.890]; it passes contract C in 6 / 6 realizations. The gain holds on every SSS camera set, on edited states, on CAR2 and on LR3 (primary RMSE 0.929).
- **The ECRO-specific share is real on the whole image but not resolved at the pre-declared transport-boundary quantity.**
  - Whole image, SSS: T / D primary 0.903 [0.882, 0.924], T / G 0.856 [0.822, 0.890].
  - Pre-declared quantity: T / D transport_boundary HIGH 0.969 [0.924, 1.017]. On it, ECRO's correspondence removes bias (bias² 0.889 [0.803, 0.983]), but the narrower kernels add variance that cancels it.
  - On LR3's coarse table, R1 adds nothing over generic light in HIGH (T / G 1.035), and helps only at geometric edges.
- **It also resolves the WL115 texture question on the fixture** (T / U texture RMSE 0.663, T / M 0.672). The checker texture is patch-material-aligned, so this is not a general texture solution.
- **It is not affordable as built:** the reconstruction subsystem costs 3.1 × U against a 1.15 × budget.

**Verdicts** (frozen mapping, §8): INFORMATION_UTILITY **INCONCLUSIVE**; TRANSPORT_CORRESPONDENCE_MECHANISM **SUPPORTED**; ECRO_INCREMENTAL_UTILITY **INCONCLUSIVE**; QUALITY_PRESERVATION **SUPPORTED**; PRACTICAL_SCENE_UTILITY **SUPPORTED**; QUALITY_PERFORMANCE **QUALITY_GAIN_COST_UNQUALIFIED**; MAIN_INTEGRATION_CANDIDACY **INCONCLUSIVE**.

No adoption, successor or merge is authorised. WL111–WL115 verdicts are preserved. U's contract-C failures on the new cameras are recorded as new evidence (§9.4).

## 1. Hypothesis and scope

- **Hypothesis.** ECRO's structured transport representation carries information that separates radiometrically incompatible observations beyond surface and material correspondence. That information should improve adaptive reconstruction at practical cost.
- **Not under test.** The mechanism is not WL113's prior-relative reconstruction. ECRO radiance is never added to the output.
- **Read-only.** ECRO weights, tables, sampling, depth and update semantics are read only. The checkpoints are CAR1 / CAR2 (SSS) and VDEN F_10202 (LR3).
- **Baseline.** WL115 U is unchanged (SCF-9, material descriptor, CT-AK).

## 2. Stage A — transport-information inventory

Implementations read:
- SSS fixture:
  - `ecro_sr115/model115.py`, `candidate115.py`, `tracer115.py` (lookup, sub-cell address);
  - `ecro_rep113/core113.py` (event-1 capture, `learned_tables`, `corrupt_car`);
  - `ecro_rep114/rt_r114.py` (CarState, frame9).
- LR3: `ecro86/model86.py` and `ecro_lr3_114a/pt114a.py` (patch lookup, `trace` in 'ecro' mode).
- Earlier inventory: WL112 (historical stack).

| candidate | physical meaning | owner / lifetime | det. / sample | support | relation to LOW / HIGH | CAR / LR3 | PT equivalent | cost | decision |
|---|---|---|---|---|---|---|---|---|---|
| **R1**: representation readout at the primary vertex toward the camera | learned outgoing radiance of events ≥ 2 at x, i.e. an expectation-level prediction of E2 + HIGH (WL112: corr 0.98 on the historical stack) | transport revision × camera; invalid after any geometry or light edit until regeneration | deterministic | CAR: 4 × 4 cells per patch (16 × 16 near contacts) × 64 direction bins, piecewise constant. LR3: one cell per patch × bins | E2 + HIGH (not E1) | common semantic interface: rep(patch, cell, bin(ω_cam)). CAR is cell-resolved; LR3 is coarse | none (needs a radiance cache) | one gather per sub-sample in the existing guide pass | **selected** |
| Bq: once-scattered response a·(c·s) | learned direct-lit outgoing radiance | revision | det. | patch × bin | intended E1 prior | CAR (regeneration), LR3 (computable) | none | einsum per revision + gather | rejected: unsupervised; WL113's Bq prior was 2.8× worse |
| latent activations y = u1 + yg | per-patch transport state (R channels × RGB) | revision | det. | patch, direction-free | generates B through a | both | none | read-only | rejected: arbitrary learned basis (no checkpoint-independent semantics), per-patch constant; R1 = a·y is its observable readout |
| event-2 table values per sample | HIGH sample / throughput | frame | sample | per sample | already aggregated in HIGH | both | — | frame instrumentation | rejected: noisy and redundant with HIGH |
| storage addresses (pid, cell, bin) | storage locations | layout | det. | — | where the table is constant | both | — | 0 | **diagnostic only** (seam classes); never an input |
| CAR contact-refinement weight w | geometric proximity to another object | geometry | det. | cell | — | CAR only | yes (geometry) | — | rejected: geometry, not ECRO-specific |
| **edir**: BSDF-free direct irradiance with shadow rays | direct illumination at x | camera × light × geometry | det. (fixed light samples) | sub-sample | E1 (and E2 via one bounce) | both (SSS: point lights; LR3: 4 fixed emitter samples) | **yes**: conventional | 1–4 shadow rays per sub-sample | **generic control G** |

Information flow (ownership):

```
renderer (frozen)       ECRO representation (frozen)          adapter (read-only, per scene)            reconstructor
native frame ─────────────────────────────────────────────────► LOW = E1 + E2, HIGH = table @ event 2 ─► log1p LOW / HIGH
primary hits (4x4) ──► patch, cell, bin(ω_cam) ──► rep(·) ──► R1 per sub-sample ──► field (μ, σ of log lum, RGB mean) ─► 4 features + relation logA_R1
                 └──► shadow rays to the lights ─────────────► edir per sub-sample ─► field ─────────────────────────────► 4 features + relation logA_edir
                 └──► keys, normal, depth, reflectance ──────► SCF-9, normal, depth, material ────────────────────────► U stem (unchanged)
                                                                                        kernels: logits + Σ_r β_r · logA_r → softmax (normalized, ≥ 0)
```

## 3. Stage B — boundary discrimination on development views

- **Script:** `stageB_r116`.
- **Views:** SSS, the 11 WL114 / WL115 development views; LR3, LD00–05. Never a decision view.
- **Pairs:** every pixel × every tap of the actual CT-AK support (dilations 1 / 2 / 4).
- **Label:** the reference T_ECRO log-luminance change > 0.1 per component.
- **Guide-compatible stratum S0:** the U guides say "same": SCF pair affinity ≥ 0.95, |Δ log ρ| < 0.05, normal dot ≥ 0.98, depth change < 3 %.
- **Full numbers:** [evaluation/116/stageB_*](../../evaluation/116/).

**Distance-controlled discrimination in S0** (AUC of |Δμ_X| for a true change > 0.1; 0.5 = no information):

| scene | component | R1 (ECRO) | R1D (deranged) | edir (generic) |
|---|---|---|---|---|
| SSS | HIGH, d = 1 / 2 / 4 | 0.81 / 0.83 / 0.85 | 0.77 / 0.75 / 0.71 | 0.56 / 0.53 / 0.48 |
| SSS | E2 + HIGH | 0.70 / 0.75 / 0.81 | 0.67 / 0.68 / 0.67 | 0.63 / 0.56 / 0.48 |
| SSS | LOW | 0.71 / 0.75 / 0.75 | 0.66 / 0.66 / 0.62 | 0.55 / 0.47 / 0.44 |
| LR3 | HIGH | 0.58 / 0.58 / 0.56 | 0.57 / 0.56 / 0.54 | 0.77 / 0.77 / 0.68 |
| LR3 | LOW | 0.54 / 0.54 / 0.54 | 0.53 / 0.53 / 0.52 | 0.87 / 0.84 / 0.80 |

**Where the R1 information is.**
- It sits at representation seams.
- SSS, HIGH: pairs crossing a CAR cell seam reach AUC 0.81–0.87 (R1) against 0.65–0.69 (R1D). Inside one cell R1 is constant: 0.61–0.66, barely above R1D.
- LR3 has one cell per patch. At patch seams R1 is informative (HIGH 0.83–0.86, R1D 0.50–0.57), but 89 % of S0 pairs lie inside one patch, where R1 is constant (0.52).
- A cell step in R1 encodes the local gradient of the learned indirect field, quantized at the representation's resolution.

**Incremental value over the existing guides.**
- Method: held-out views, logistic model of "incompatible" with the U guide differences and the noisy 4-spp LOW / HIGH differences as the base. Values are test AUC gains over the base.

| scene | component | + R1 | + R1D | + edir | + edir + R1 |
|---|---|---|---|---|---|
| SSS | HIGH (all pairs) | **+0.051** | +0.006 | +0.002 | +0.051 |
| SSS | E2 + HIGH | +0.046 | +0.004 | +0.027 | **+0.072** |
| SSS | LOW | +0.035 | +0.001 | +0.023 | **+0.058** |
| LR3 | HIGH | +0.011 | +0.001 | +0.010 | **+0.020** |
| LR3 | LOW | +0.001 | −0.001 | **+0.090** | +0.090 |

**Kernel leakage.**
- Measured on U_r0's first-pass kernels: the kernel weight on truly incompatible taps (Δ > 0.1).
- SSS HIGH: 0.8–2.7 % of the weight. R1 flags 56–67 % of it at a false-flag cost of 1–3 % of the compatible weight. R1D flags 45–58 % at 5–20 % false flags; edir flags 20–39 %.
- LR3: R1 flags 15–24 %, edir 16–43 %.

**Stage B reading.**
- R1 is genuine, correspondence-dependent boundary information for HIGH (and E2 + HIGH), beyond SCF-9, material, normal, depth and the noisy radiance. It is quantized by the representation's cells.
- Generic direct light carries the complementary E1 / LOW information.
- On LR3's coarse representation the ECRO information is sparse.
- Texture boundaries inside a cell carry no R1 information. The WL115 texture question therefore needed its own check (§9.5).

## 4. Stage C — the selected mechanism

**TCK, transport-compatibility kernel modulation** (`recon_r116`).

**The descriptor field** (from a scene adapter; never a reference). For each descriptor X, over the pixel's valid 4 × 4 sub-samples:
- μ and σ of log(lum X + ε), with ε = 1e-3 × the frame's mean valid luminance;
- the RGB mean.

**Integration.** The mechanism has two parts, one relation per descriptor:
1. **Features.** 4 extra stem inputs per relation: log1p of the RGB mean, and σ. They pass through a zero-initialized 3 × 3 convolution added to the stem output.
2. **Kernel modulation.** For pass p (dilation d), component c ∈ {LOW, HIGH} and tap q:
   - logits' = logits + Σ_r β_r[p, c] · logA_r(p, q);
   - logA_r = max(−(μ_p − μ_q)² / (2(0.05² + σ_p² + σ_q²)), −20). This is a Gaussian overlap of the two pixels' descriptor distributions. It is 0 when either pixel has no valid sample.
   - β_r = softplus(head_b(f)) ≥ 0 per pixel, from a zero-weight head with bias −9.

**Mathematical effect.**
- The a-trous softmax is unchanged, so kernels stay normalized and non-negative and a constant field is preserved.
- β = 0 gives U exactly.
- The modulation can only lower a tap's weight relative to the others, so the effective support can only shrink. Mixed pixels (large σ) are softened automatically.
- Excessive rejection would show up as higher variance. That is measured (bias / variance decomposition, kernel visualizations).
- Learned per-pixel β lets the predictor switch the relation off where it misleads, for example at representation seams.

**Retained / discarded.**
- Retained: the transport-response level and its within-pixel spread.
- Discarded: addresses, sub-cell structure, colour beyond the RGB mean, directions other than toward the camera.

**Known false correspondences.**
- Cell and bin seams of R1 with a continuous expected radiance.
- Within-cell variation, which is invisible to R1.
- LR3's coarse patches.

**Arms and controls.**
- Every arm uses U_k's seed. The AMNet part starts from U_k's exact initial weights; the extra modules are built under a forked RNG with zero weights. Every batch makes the identical generator calls.
- `train_r116 check`: for all 12 realizations (SSS and LR3), the initial weights equal WL115 U_k's, and the first batch's radiance and base features are identical. The first loss differs by 0.05–0.1 % (β ≈ 1.2e-4 at initialization).
- The final arm definitions follow the Stage E refinement (§6): G = U + edir, T = G + R1, D = G + R1D.

**Cost budget.** Camera-changing reconstruction subsystem T / U ≤ 1.15. The online acquisition runs inside the guide pass (`Ctx116X.guide_pass_x`, LR3 `guide_pass_x`); the reconstruction runs as a CUDA graph (`GraphT`).

## 5. Stage D — extraction and correctness

All tests passed (`stageD_r116`; [evaluation/116/stageD__*](../../evaluation/116/)).

| test | SSS (CAR1, F1_W0) | LR3 (LD00) |
|---|---|---|
| native frame unchanged by a descriptor pass (same seed) | bitwise | bitwise |
| R1 / R1D = host recomputation of the table at the captured addresses | bitwise (4,194,304 sub-samples) | bitwise (3,686,369) |
| camera cycling V0 → other → V0 | bitwise on revisit, different between cameras | — |
| transport revision SEQ_C state 1 → 3 → 1 | R1 changes with the state, returns bitwise | — |
| identity relabeling (3 bijections; LR3 to arbitrary 31-bit labels) | T output bitwise identical | bitwise identical |
| β = 0 with U_r0's weights in the base | equals U_r0 (rel. 4.7e-6; head GEMM vs conv path) | 1.5e-5 |
| fused vs reference operator on modulated logits | 6.9e-8 | 7.5e-8 |
| kernel normalization / non-negativity | max deviation 4.8e-7, min 0 | same |
| constant field (LOW 0.37, HIGH 0.74) | max deviation 2e-7 / 3.6e-7 | 3.3e-7 / 6e-7 |
| no target leakage | structural: fields come only from the descriptor pass (no reference read) | same |

- **Object count.** R1 is a value field. It carries no identity or count, and SCF-9's object-count invariance is WL115's.
- **Online pass.** The guide pass with the descriptor computed from the same hits is checked against the separate passes (guides bitwise, field bitwise) as part of timing (`timing_r116`).

## 6. Stage E — development validation, failure diagnosis and the refinement

All numbers in this section come from development views only: realization 0, the 11 development views, 4 spp, 8 replicates. Values are debiased-MSE ratios against U_r0, GM over views. One realization cannot separate the mechanism from training-seed noise; these results direct development only.

### 6.1 First candidate: single-relation TCK (T1 = R1, G1 = edir, D1 = R1D)

| arm vs U | primary | transport_boundary TOTAL (LOW / HIGH) | material boundary | texture boundary | CAR seam (creases) | silhouette |
|---|---|---|---|---|---|---|
| T1 | 0.849 | 1.012 (1.058 / 0.872) | 0.588 | 0.534 | 0.567 | 0.947 |
| G1 | 0.745 | 0.833 (0.798 / 0.876) | 0.578 | 0.639 | 0.492 | 0.912 |
| D1 | 0.985 | 1.013 (1.022 / 0.840) | 0.830 | 0.782 | 0.929 | 1.002 |

**Failure.** In the mechanism ROI (TOTAL), T1 gave no gain while the generic G1 did.

**Diagnosis.** Each step tested a distinct cause.
- **Information.** R1 improved HIGH everywhere: 0.87 overall and inside transport_boundary. Its correspondence matters: T1 / D1 is 0.86 on primary and 0.61 on creases.
- **Utilization.** The learned β put T1's relation on the pass-2 HIGH kernel (1.54) and G1's on the pass-3 LOW kernel (1.88). The predictor used each descriptor on the component it informs.
- **Evaluation.** transport_boundary TOTAL error is LOW-dominated (direct light), and R1 (events ≥ 2) carries no E1 information by construction. Single-descriptor arms also made T vs G a comparison between two substitutes, not the ECRO increment the brief asks for.
- **Not the cause.** An encoding defect is unlikely: Stage D showed the field is exact, and β is learned per component. Representation seams are not dominant: D1's seam-driven relation lost to T1.

### 6.2 The one substantive refinement: component-semantic relations

- **Intervention.** Every non-U arm carries the generic direct-light relation. T adds the ECRO relation; D adds the deranged one. So G = (edir), T = (edir, R1), D = (edir, R1D), with one β set per relation.
- **Expected consequence.** T / G < 1 in HIGH (in transport_boundary and overall), and T / D < 1.
- **Control.** The refined T_r0 was trained with the same seed. G_r0 = G1_r0, since the single edir relation is the same function class: extra parameters would see zero inputs and receive zero gradients.
- **Committed separately:** `babc7fb2`. The first candidate's models and evaluation are kept as T1 / D1 (`models_dev`, `eval_dev_c1`).

**Result** (refined T_r0 vs G_r0, same seed):

| T / G | primary | transport_boundary | tb_high | silhouette | texture boundary | sss rim | mixed coverage |
|---|---|---|---|---|---|---|---|
| HIGH | 0.919 | **0.899** | 0.892 | 0.895 | 0.552 | 0.856 | 0.890 |
| LOW | 1.028 | 1.093 | 1.040 | 1.086 | 0.724 | 1.13 | 1.102 |
| TOTAL | 1.011 | 1.056 | 1.014 | 1.324 | 0.661 | 1.08 | 1.233 |

- T against U: primary 0.753, transport_boundary 0.880, texture boundary 0.422, but silhouette 1.207.
- β: R1 relation on the pass-3 HIGH kernel (0.75); edir on the pass-3 LOW kernel (1.88).
- **Reading.** The expected HIGH increment appears on top of generic direct light. LOW and TOTAL at silhouettes and mixed coverage are worse for this realization, which the final six realizations must resolve.

### 6.3 Criteria history (disclosed)

1. The criteria and verdict mappings were committed in `1e700f0e`, before the refined result was seen. All comparisons there used transport_boundary TOTAL.
2. After the refined development result, the protocol was frozen in `a6d8b441`, before any final training or sealed evidence. It adds a component declaration: R1 is expected to benefit HIGH and E2, edir LOW and E1. This follows the brief's instruction to declare expected components and Stage B / Stage E.
   - The ECRO-specific comparisons (T / G, T / D) are decided on the HIGH component of transport_boundary. ECRO_INCREMENTAL_UTILITY also requires T / G TOTAL hi95 ≤ 1.05, so a HIGH gain bought with a TOTAL loss cannot count as support.
   - The T / U mechanism verdict, quality preservation and the practical scene stay on TOTAL.
   - The draft TOTAL comparisons are reported alongside.

## 7. Final execution

- **Training.** 36 final runs: T / G / D × 6 realizations on SSS (CAR1) and on LR3, 20,000 steps each, final weights only. They ran in three lanes (one per arm, SSS first, then LR3) from 2026-12-03 17:45 to 2026-12-04 02:55. GPU memory stayed at 7.1–9.9 GB in the NVML watch (5-min samples), inside the ~12 GB budget. No run failed or was repeated.
- **Evaluation.**
  - SSS sealed116 Y00–Y13 at 1 / 2 / 4 / 6 / 8 spp, 8 replicates each.
  - SSS continuity sets (sealed115, WL114 sealed, development views) at 4 spp; edits E_geo1–3 / E_lgt1–3 and CAR2 at 1 and 4 spp.
  - LR3 final116 LG00–LG11 at 1 / 2 / 4 / 8 spp, and LR3 continuity at 4 spp.
  - Timing ran exclusively after evaluation (clean before / after in both scenes).
- **Execution fix (non-scientific).** The first analysis stopped on a read error: the filter selecting LR3 timing resolutions (`"x" in key`) also matched `excl_before`. The resolutions are now selected by record shape. Fixed in `7096c798`; no criterion, mapping or input changed. The chain wrote `final.status` although the analysis had failed, so figures and package were rebuilt after the fix.
- **Reference qualification and the pre-declared escalation.**
  - First analysis: SSS 10 / 14 views qualified. Y02, Y07, Y10 and Y11 had reference SE / smallest decision-arm RMSE of 0.104–0.128 (limit 0.10). LR3: 5 / 12 qualified (0.102–0.143).
  - The pre-declared escalation ran once (blocks 32–63, same seed rule; `4f96f511`) for exactly those views. The evaluation items of those views were moved aside and recomputed.
  - After escalation: SSS 14 / 14 qualified (largest ratio 0.094). LR3 10 / 12. LG00 (0.102) and LG03 (0.101) still fail and are excluded, as the protocol requires.
  - The pre-escalation analysis is kept (`analysis__*_pre_escalation.json`). Its verdicts are identical except PRACTICAL_SCENE_UTILITY, which was INCONCLUSIVE then because only 5 LR3 views qualified (8 needed).

## 8. Verdicts (frozen mapping, after escalation)

All ratios below are debiased-MSE ratios at 4 spp unless marked RMSE. Each is the geometric mean over 6 paired training realizations, with a 95 % t interval. SSS: 14 qualified sealed116 views. LR3: 10 qualified final116 views.

| verdict | disposition | deciding evidence |
|---|---|---|
| INFORMATION_UTILITY | **INCONCLUSIVE** | T / D transport_boundary HIGH: SSS 0.969 [0.924, 1.017], LR3 0.992 [0.966, 1.019]. Neither upper bound is below 1, and neither lower bound reaches 1 |
| TRANSPORT_CORRESPONDENCE_MECHANISM | **SUPPORTED** | T / U transport_boundary 0.817 [0.789, 0.847] (GM ≤ 0.90, hi95 < 1), with preservation SUPPORTED |
| ECRO_INCREMENTAL_UTILITY | **INCONCLUSIVE** | T / G transport_boundary HIGH 0.941 [0.913, 0.970] and T / G TOTAL 0.957 [0.913, 1.003] (≤ 1.05) meet their parts. T / D HIGH 0.969 [0.924, 1.017] does not. Not GENERIC_ONLY, because T / G HIGH is below 1 |
| QUALITY_PRESERVATION | **SUPPORTED** | T / U primary RMSE 0.865 [0.840, 0.890]. Largest important-ROI upper bound: sss_interior RMSE 1.020 [1.006, 1.035] (limit 1.10). Contract C: T passes 6 / 6 realizations with no new failure |
| PRACTICAL_SCENE_UTILITY | **SUPPORTED** | LR3 T / U primary RMSE 0.929 [0.896, 0.962]; transport_boundary 0.922 [0.877, 0.969] |
| QUALITY_PERFORMANCE | **QUALITY_GAIN_COST_UNQUALIFIED** | camera-changing subsystem T / U 3.14 (SSS) and 3.08 (LR3 640 × 360) against the 1.15 limit |
| MAIN_INTEGRATION_CANDIDACY | **INCONCLUSIVE** | by the mapping: the incremental verdict is INCONCLUSIVE, not NOT_SUPPORTED. READY_FOR_REVIEW is excluded twice, by the incremental verdict and by the cost |

In short: the TCK mechanism with transport descriptors clearly improves reconstruction, and quality is preserved. The ECRO-specific part (R1 against the same mechanism with generic light or a deranged R1) is real on the whole image but not resolved on the pre-declared deciding quantity. The implementation is 3× over the cost budget.

## 9. SSS — matched comparisons

### 9.1 Decision quantities

| comparison | transport_boundary TOTAL | TB LOW | TB HIGH | primary TOTAL | primary HIGH |
|---|---|---|---|---|---|
| T / U | **0.817** [0.789, 0.847] | 0.797 [0.766, 0.829] | 0.833 [0.793, 0.875] | 0.748 [0.706, 0.793] | 0.819 [0.785, 0.855] |
| G / U | 0.854 [0.797, 0.916] | 0.801 [0.741, 0.865] | 0.885 [0.846, 0.925] | 0.874 [0.820, 0.932] | 0.966 [0.917, 1.016] |
| D / U | 0.856 [0.817, 0.898] | 0.816 [0.776, 0.857] | 0.859 [0.834, 0.886] | 0.829 [0.792, 0.867] | 0.896 [0.869, 0.924] |
| T / G | 0.957 [0.913, 1.003] | 0.995 [0.929, 1.066] | **0.941** [0.913, 0.970] | 0.856 [0.822, 0.890] | 0.848 [0.839, 0.858] |
| T / D | 0.954 [0.924, 0.986] | 0.977 [0.950, 1.004] | **0.969** [0.924, 1.017] | 0.903 [0.882, 0.924] | 0.914 [0.885, 0.945] |
| G / D | 0.997 [0.925, 1.075] | 0.982 [0.906, 1.063] | 1.030 [0.999, 1.062] | 1.055 [1.014, 1.098] | 1.078 [1.039, 1.118] |

**Per realization** (k = 0 … 5):
- T / U transport_boundary: 0.819, 0.802, 0.840, 0.848, 0.825, 0.773.
- T / G TB HIGH: 0.916, 0.979, 0.970, 0.917, 0.925, 0.942.
- T / D TB HIGH: 0.943, 0.994, **1.032**, 0.903, 0.983, 0.966. Realization 2 is the one reversal.
- T / U primary: 0.758, 0.736, 0.790, 0.752, 0.780, 0.677.

**Equal-spp tables** (GM relative RMSE over the 6 realizations; primary):

| spp | R3C | M | U | G | T | D |
|---|---|---|---|---|---|---|
| 1 | 0.0258 | 0.0241 | 0.0239 | 0.0227 | **0.0213** | 0.0224 |
| 4 | 0.0148 | 0.0155 | 0.0151 | 0.0141 | **0.0130** | 0.0137 |
| 8 | 0.0116 | 0.0126 | 0.0121 | 0.0112 | **0.0103** | 0.0108 |

T is the most accurate arm at every spp, including against the R3C anchor. T at 6 spp (0.0113) is better than U at 8 spp (0.0121). The T / U, T / G and T / D ratios are stable across 1–8 spp (T / D primary 0.900–0.907, T / D TB 0.939–0.955).

### 9.2 Region breakdown (T / U, T / G, T / D)

| ROI | T / U | T / G | T / D |
|---|---|---|---|
| material_boundary | 0.580 [0.536, 0.627] | 0.778 [0.685, 0.883] | 0.889 [0.837, 0.943] |
| texture_boundary | 0.439 [0.384, 0.503] | 0.384 [0.344, 0.429] | 0.724 [0.697, 0.752] |
| cls_car_seam (CAR cell seams) | 0.602 [0.546, 0.663] | 0.828 [0.778, 0.882] | 0.864 [0.833, 0.896] |
| contact | 0.667 [0.619, 0.719] | 0.756 [0.717, 0.798] | 0.839 [0.803, 0.877] |
| shadow | 0.690 [0.661, 0.720] | 0.899 [0.868, 0.932] | 0.905 [0.831, 0.985] |
| mixed_coverage | 0.742 [0.687, 0.802] | 0.957 [0.834, 1.097] | 0.951 [0.897, 1.007] |
| cls_smooth | 0.767 [0.739, 0.797] | 0.889 [0.848, 0.933] | 0.884 [0.857, 0.911] |
| silhouette | 0.947 [0.866, 1.035] | 1.112 [0.961, 1.286] | 0.962 [0.905, 1.023] |
| sss_interior | 1.041 [1.012, 1.070] | 1.056 [1.022, 1.090] | 1.028 [0.989, 1.067] |
| key_only_boundary | 1.042 [0.916, 1.186] | 1.216 [1.024, 1.444] | 1.145 [0.894, 1.467] |
| cls_sss_rim | **1.174** [1.100, 1.253] | 1.107 [1.040, 1.177] | 0.941 [0.877, 1.010] |

- **Improved:** material, texture and contact boundaries, CAR cell seams, shadows, and smooth regions.
- **Regressed:** the SSS sphere rim (T / U 1.174) and slightly the SSS interior (1.041). D shows the same rim regression (D / U 1.247), while T / D at the rim is 0.941. So the rim loss comes from adding an R1-type field (true or deranged), not from R1's correspondence.
- **key_only_boundary** (SCF key changes without a material change) is worse than G (1.216 [1.024, 1.444]), on few pixels.
- **Representation seams did not cause net false-correspondence damage.** At CAR cell seams T is better than U (0.602) and better than D (0.864). Stage B had flagged these seams as the main source of false R1 steps.

### 9.3 Bias, variance and the learned modulation

This is a descriptive post-analysis (`decomp_r116.py`, written after the frozen analysis; no decision uses it). For each realization it sums bias² and variance over the qualified views at 4 spp, from the 8-replicate moments stored with every evaluation item. Ratios are paired GMs with t intervals over the 6 realizations.

| region (SSS) | T / U bias² | T / U variance | T / G bias² | T / G variance | T / D bias² | T / D variance |
|---|---|---|---|---|---|---|
| primary | **0.571** [0.513, 0.635] | 0.958 [0.892, 1.028] | 0.643 [0.583, 0.710] | 1.076 [1.020, 1.134] | 0.798 [0.733, 0.868] | 0.992 [0.942, 1.044] |
| transport_boundary | 0.763 [0.698, 0.834] | **1.310** [1.137, 1.509] | 0.845 [0.720, 0.992] | 1.441 [1.248, 1.664] | 0.933 [0.849, 1.025] | 1.058 [0.907, 1.235] |
| TB HIGH | 0.700 [0.627, 0.781] | 1.105 [1.024, 1.193] | 0.873 [0.809, 0.941] | 1.102 [0.970, 1.252] | **0.889** [0.803, 0.983] | 1.059 [0.955, 1.174] |
| texture_boundary | 0.320 [0.258, 0.397] | 0.481 [0.419, 0.552] | 0.238 [0.212, 0.266] | 0.592 [0.535, 0.654] | 0.633 [0.540, 0.742] | 0.840 [0.689, 1.024] |
| cls_car_seam | 0.421 [0.351, 0.506] | 0.704 [0.661, 0.749] | 0.680 [0.607, 0.762] | 0.949 [0.916, 0.984] | 0.784 [0.720, 0.853] | 0.932 [0.903, 0.962] |
| cls_sss_rim | 1.005 [0.809, 1.249] | 1.785 [1.516, 2.102] | 0.872 [0.689, 1.105] | 1.704 [1.401, 2.073] | 0.823 [0.745, 0.908] | 1.069 [0.859, 1.331] |

- **On SSS the gain is lower systematic bias.** The rejection narrows the support at boundaries, as Stage C predicted, so boundary variance rises (transport_boundary variance 1.31 × U, sphere rim 1.79 ×).
- **The correspondence effect is real but cancelled on the deciding quantity.** On TB HIGH, T / D bias² is resolved below 1 (0.889 [0.803, 0.983]). The variance cost (1.059) cancels it in the MSE (0.969 [0.924, 1.017]), which is why INFORMATION_UTILITY is unresolved.
- **The sphere-rim regression is variance**, about 1.7–1.8 × U and G. D shows it too.
- **LR3 is the opposite:** the gain is mainly variance. T / U on transport_boundary has variance 0.777 [0.675, 0.895] and bias² 1.059 [0.995, 1.127]. Silhouette and fine geometry improve in both parts.

**Learned modulation β** (mean over the 6 realizations and the decision views; layout relation × pass × component):

| arm (SSS) | region | edir, pass 3 LOW | edir, pass 2 HIGH | R1 / R1D, pass 2 HIGH | R1 / R1D, pass 3 HIGH | R1 / R1D, any LOW |
|---|---|---|---|---|---|---|
| G | all / transport_boundary | 2.09 / 4.30 | 0.11 / 0.16 | — | — | — |
| T | all / transport_boundary | 2.50 / 4.23 | 0.01 / 0.02 | **1.32 / 1.86** | 0.54 / 0.67 | ≤ 0.37 / ≤ 0.41 |
| D | all / transport_boundary | 2.87 / 4.76 | 0.03 / 0.06 | 0.92 / 1.17 | 0.43 / 0.47 | ≤ 0.23 / ≤ 0.26 |

- **Every realization uses the relations on their declared components.** In all 12 T realizations, R1's β is mostly on HIGH (HIGH / LOW sum 2.7–3.4 on SSS, 4.5–7.3 on LR3), and edir's largest β is on pass-3 LOW.
- **Stronger on transport boundaries.** β is larger there than in smooth regions (T's R1 pass-2 HIGH: 1.86 against 1.33).
- **The deranged relation gets less trust:** D's β is about 70 % of T's.
- **Once R1 is present, T switches off the edir relation on HIGH** (0.01 against G's 0.11).
- **LR3 shows the same pattern:** T's R1 pass-2 HIGH β is 2.7, and edir pass-3 LOW is about 70.
- **Composed kernels** (`kernels_*.png`; U and T at four transport-boundary pixels, the exact Jacobian of the three passes) show the intended effect: T's HIGH kernel stops at transport edges that U's kernel crosses.

### 9.4 Absolute quality (WL115 contract C, sealed116)

- **T:** 6 / 6 realizations pass. The largest |signed bias| is 0.29 % (material boundary, k = 0); silhouette gradient ratio 0.980–0.995. Silhouette RMSE vs R3C@4 is 0.934 [0.907, 0.963]; material boundary 0.707 [0.683, 0.731].
- **G:** 6 / 6 pass.
- **U on the new views:** fails in 2 / 6 realizations: k = 1 silhouette bias −1.04 %, k = 2 material-boundary bias +1.27 %. Its material-boundary bias is 0.07–1.27 % across realizations.
- **Attribution T vs U:** no new failures; both of U's failures are resolved by T.
- WL115 recorded U's contract-C qualification as a thin margin (0.98 % against 1 %). On the new sealed116 cameras that margin does not hold. WL115's verdict, made on its own views, is preserved. This is new evidence about U, not a rewrite.

### 9.5 Texture boundary (the WL115 open question)

| comparison (texture_boundary RMSE) | ratio |
|---|---|
| T / U | **0.663** [0.619, 0.709] |
| T / M-fixed (same seed) | **0.672** [0.628, 0.718] |
| U / M-fixed (WL115 quantity, these views) | 1.013 [0.934, 1.100] |
| G / U | 1.069 [0.981, 1.166] |

The pre-declared rule (T / U and T / M upper bounds ≤ 1.0) is met: texture_issue_addressed = true. The improvement is not generic: G does not help texture (G / U MSE 1.144). D helps less than T: T / D texture MSE 0.724 [0.697, 0.752], D / U 0.607. Continuity sets agree (T / U texture MSE 0.359 on sealed115, 0.383 on WL114 sealed, 0.385 on development views).

**Why it works here.**
- In this fixture the texture is the checker box. Each checker square is its own patch material: `ecro_material100/common100.py:50` assigns material 6 or 7 per patch by (u + v) mod 2, and the reflectance is `ALBF[PMATU[pid]]`, constant per patch.
- R1 is learned outgoing radiance, so it carries the patch reflectance and steps exactly at the checker edges (`maps_sss_Y00.png`, μ of log R1).
- The relation turns that step into an explicit rejection. U only receives the per-sample reflectance as stem input.
- D's permuted field also steps at most patch seams, so D helps too, but less.
- On LR3, T does not improve texture boundaries: T / U 1.012, T / G 1.085 [1.039, 1.134].
- So T resolves the WL115 texture question for this fixture through a field aligned with the fixture's patch-material texture. This is not shown to be a general texture mechanism.
- Whether an explicit relation on the evaluated reflectance (no ECRO) would do the same was not tested.

### 9.6 Edits, CAR2, continuity and development views

| set (4 spp) | T / U primary | T / U TB | T / G primary | T / G TB |
|---|---|---|---|---|
| edited (E_geo1–3, E_lgt1–3) | 0.654 [0.600, 0.712] | 0.797 [0.747, 0.851] | 0.871 [0.773, 0.983] | 0.997 [0.948, 1.048] |
| CAR2 (CAR1-trained weights) | 0.739 [0.716, 0.764] | 0.836 [0.796, 0.877] | 0.913 [0.883, 0.945] | 0.985 [0.936, 1.038] |
| sealed115 (WL115 cameras) | 0.685 [0.645, 0.727] | 0.847 [0.825, 0.870] | 0.810 [0.775, 0.846] | 0.965 [0.928, 1.005] |
| WL114 sealed | 0.742 [0.714, 0.770] | 0.813 [0.784, 0.843] | 0.884 [0.850, 0.919] | 0.979 [0.936, 1.023] |
| development (F1–F3, SEQ_C) | 0.732 [0.702, 0.765] | 0.851 [0.827, 0.875] | 0.992 [0.956, 1.030] | **1.061** [1.018, 1.105] |

- T / U holds everywhere: on edited geometry and light states (where R1 comes from the regenerated table), on CAR2 and on every camera set.
- T / G on transport_boundary TOTAL is near 1 everywhere, as on the decision set.
- On the 11 development views (states F1–F3 and SEQ_C, not decision states), T is worse than G on transport_boundary: 1.061 [1.018, 1.105]; T / D 1.018 [0.984, 1.053]. This repeats the Stage E single-realization observation, now over 6 realizations. Those development views were used to choose the refinement, so this is a stated failure on the development states, not new sealed evidence.

## 10. LR3 (practical scene)

| comparison | primary | transport_boundary | TB HIGH | silhouette | fine_geometry | mixed_coverage | texture_boundary |
|---|---|---|---|---|---|---|---|
| T / U | 0.862 [0.803, 0.926] | 0.922 [0.877, 0.969] | 1.014 [0.973, 1.057] | 0.753 [0.699, 0.811] | 0.583 [0.536, 0.634] | 0.763 [0.712, 0.817] | 1.012 [0.969, 1.058] |
| G / U | 0.859 [0.822, 0.897] | 0.897 [0.866, 0.929] | 0.979 [0.953, 1.007] | 0.933 [0.871, 1.000] | 0.911 [0.853, 0.972] | 0.958 [0.893, 1.028] | 0.933 [0.883, 0.985] |
| T / G | 1.004 [0.943, 1.070] | 1.027 [0.979, 1.078] | **1.035** [1.008, 1.063] | 0.807 [0.757, 0.860] | 0.640 [0.602, 0.681] | 0.796 [0.739, 0.858] | 1.085 [1.039, 1.134] |
| T / D | 0.959 [0.888, 1.035] | 0.984 [0.934, 1.037] | 0.992 [0.966, 1.019] | 0.824 [0.783, 0.867] | 0.708 [0.662, 0.757] | 0.811 [0.778, 0.846] | 1.010 [0.956, 1.067] |

- **Practical utility:** T improves LR3 against U (primary RMSE 0.929; the verdict criterion is met). The whole-image gain is matched by the generic G (T / G primary 1.004).
- **On LR3's HIGH component, R1 is slightly harmful relative to generic light:** T / G TB HIGH 1.035 [1.008, 1.063], per realization 1.003–1.069. This matches Stage B: LR3's coarse table carries little within-patch HIGH information (89 % of S0 pairs lie inside one patch).
- **Where R1 helps on LR3, it helps through correspondence at geometric edges:** silhouette, fine geometry and mixed coverage improve against G (0.807 / 0.640 / 0.796) and against D (0.824 / 0.708 / 0.811). Patch seams follow geometry there.
- **Texture boundary is worse than G** on LR3 (1.085 [1.039, 1.134]).
- **Equal spp** (primary GM relative RMSE at 1 / 4 / 8 spp): U 0.0577 / 0.0418 / 0.0357, G 0.0511 / 0.0388 / 0.0336, T 0.0513 / 0.0388 / 0.0337, R3U 0.0662 / 0.0396 / 0.0334. T and G are better than WL115's R3U control at 1–4 spp and about equal at 8 spp (0.0337 / 0.0336 against 0.0334).
- **Continuity** (WL115 final LF00–LF11 + V0): T / U primary 0.795 [0.729, 0.866], TB 0.829 [0.785, 0.876].

## 11. Cost

Medians, exclusive GPU, RTX 5080. The camera-changing subsystem is the guide pass (with descriptors) plus the reconstruction.

| component (ms) | SSS 512² U | G | T | LR3 640 × 360 U | G | T | LR3 1280 × 720 U | T |
|---|---|---|---|---|---|---|---|---|
| guide pass | 3.52 | 5.23 | 6.64 | 3.54 | 6.94 | 7.68 | 6.44 | 21.46 |
| reconstruction | 1.39 | 6.34 | 8.86 | 1.21 | 4.81 | 6.85 | 6.16 | 46.21 |
| **subsystem** | 4.92 | 11.56 | 15.46 | 4.73 | 11.80 | 14.59 | 12.60 | 67.69 |
| subsystem / U | 1 | 2.35 | **3.14** | 1 | 2.49 | **3.08** | 1 | 5.37 |
| native frame, 4 spp | 27.06 | | | 10.12 | | | 12.94 | |
| static end-to-end (4 spp) / U | | | 1.26 | | | 1.50 | | 3.10 |

- **The budget (subsystem ≤ 1.15 × U) is missed by about 3×** on both scenes, and by 5.4× at 1280 × 720.
- **Where the cost is.**
  - Reconstruction: the relation is evaluated in PyTorch inside the CUDA graph, one Gaussian overlap per tap, pass, component and relation, outside the fused a-trous kernel. Reconstruction alone is 6.4× U.
  - Guide pass: R1 adds one table gather per sub-sample (+1.4 ms on SSS); edir adds 1–4 shadow rays per sub-sample (+1.7 ms SSS, +3.4 ms LR3).
- **Even a zero-cost relation would miss the budget:** the guide pass alone takes the SSS subsystem to (6.64 + 1.39) / 4.92 = 1.63 × U.
- **Equality checks** in the timing runs: the fused online guide pass gives guides and fields bitwise equal to the separate passes, and the CUDA-graph reconstruction equals the eager one (relative difference 0).

## 12. Interpretation (the brief's questions)

**1. Does ECRO expose useful transport-boundary information beyond SCF-9 and the material guides?**
- **Yes on the SSS fixture, mainly for HIGH.**
  - Stage B: R1 adds +0.051 test AUC for HIGH incompatibility over the U guides plus the noisy radiance (R1D +0.006).
  - In reconstruction, T beats D (same mechanism and field statistics, deranged correspondence) on the whole image: primary 0.903 [0.882, 0.924], primary HIGH 0.914 [0.885, 0.945], transport_boundary TOTAL 0.954 [0.924, 0.986]. It also wins at CAR seams (0.864) and contacts (0.839).
  - The bias it removes on TB HIGH is resolved (T / D bias² 0.889 [0.803, 0.983]).
  - The pre-declared deciding quantity, TB HIGH MSE, is not resolved (0.969 [0.924, 1.017]; realization 2 is reversed at 1.032), hence INCONCLUSIVE.
- **On LR3, R1 carries no net HIGH information** (T / D TB HIGH 0.992, T / G 1.035). It helps only where patch seams follow geometric edges (silhouette, fine geometry, mixed coverage).

**2. Can that information be used reliably during adaptive filtering?**
- **The mechanism behaves as designed.**
  - Kernels stay normalized and non-negative (Stage D).
  - β is learned on the declared components and is stronger at transport boundaries.
  - Composed kernels stop at transport edges.
  - T passes contract C 6 / 6 and fixes U's two contract failures.
- **Against U it is reliable:** better on every SSS camera set, on edited states, on CAR2 and on LR3.
- **The ECRO-specific relation is not reliable across states and regions.** It regresses on:
  - the development states (T / G transport_boundary 1.061 [1.018, 1.105]);
  - the SSS sphere rim (variance);
  - key-only boundaries against G;
  - LR3 texture and TB HIGH against G.

**3. Is the benefit incremental over generic information?**
- **On SSS: on the whole image yes; at the pre-declared transport-boundary quantity not resolved.**
  - Whole image: T / G primary 0.856 [0.822, 0.890]. About two thirds of that log gain is correspondence-dependent (T / D 0.903); about one third comes with any R1-type field (D / G 0.948). Capacity is +774 parameters over G, and D matches T exactly.
  - Transport boundary: T / G HIGH 0.941 [0.913, 0.970] passes, T / D HIGH 0.969 [0.924, 1.017] does not.
- **On LR3: no** (T / G primary 1.004, TB HIGH 1.035 [1.008, 1.063]), except at geometric edges.
- ECRO_INCREMENTAL_UTILITY is INCONCLUSIVE.

**4. Is the benefit caused by reduced systematic bias, variance, or both?** (descriptive decomposition, §9.3)
- **SSS: reduced bias**, partly paid for with variance at boundaries. T / U bias² is 0.571 on primary and 0.763 on transport_boundary; variance is 0.958 and 1.310.
- The correspondence-dependent part on TB HIGH is a bias reduction (0.889) that the added variance (1.059) cancels.
- **Texture boundaries: both parts fall** (bias² 0.320, variance 0.481).
- **LR3: mainly variance** (transport_boundary variance 0.777, bias² 1.059).

**5. Does it generalize across supported cameras, states and scene families?**
- **T against U generalizes.**
  - Three independent SSS camera sets: primary 0.685–0.748, transport_boundary 0.813–0.847.
  - Edited geometry and light states, with R1 from the regenerated tables: 0.654 / 0.797.
  - The CAR2 checkpoint: 0.739 / 0.836.
  - The separately trained LR3 practical scene: 0.862 / 0.922.
- **The ECRO increment does not generalize in the same way.**
  - It is fixture- and state-dependent: T / G transport_boundary 0.957–0.997 on sealed and edited sets, 1.061 on the development states.
  - It is absent on LR3 except at geometric edges.
- Cross-scene weight transfer was not tested; each scene is trained separately, per WL115.

**6. Is it affordable in the intended renderer?**
- **No.** The camera-changing subsystem is 3.14 × U on SSS and 3.08 × on LR3 640 × 360 (budget 1.15 ×). Static end-to-end at 4 spp is 1.26 × / 1.50 × (3.10 × at 1280 × 720).
- The generic G alone is 2.35 ×.
- **Implementation causes.** The relation is computed outside the fused a-trous kernel, and the acquisition adds shadow rays and table gathers per sub-sample.
- With the present acquisition even a free relation would leave 1.63 × on SSS. Whether a fused, cheaper realization can meet the budget was not measured.

**7. Does it address the unresolved WL115 texture issue, or is that a distinct problem?**
- **On the SSS fixture it is addressed by the pre-declared rule:** T / U texture RMSE 0.663 [0.619, 0.709], T / M 0.672 [0.628, 0.718].
- **The cause is fixture-specific** (§9.5). The checker squares are patch materials, so R1 steps at the texture edges, and the explicit relation rejects across them.
- On LR3 there is no texture gain (T / U 1.012, T / G 1.085).
- **What this says about WL115:** U's texture deficit is not a lack of reflectance information, since U already receives the reflectance. It is removed when an explicit relation acts on a field that changes at the edge. Whether a non-ECRO reflectance relation would suffice is untested, so a general texture solution is not shown.

The overall mechanism did not fail (TRANSPORT_CORRESPONDENCE_MECHANISM SUPPORTED). The ECRO-specific claim is unresolved and the economics failed, so questions 8–10 are answered for those parts.

**8. What failed?**
- **Economics, clearly:** see question 6.
- **For the ECRO increment, not the source information or its encoding.**
  - Stage B information is present on SSS, and Stage D shows the field is exact.
  - Utilization works: β sits on the right component.
- **What limits the net gain at the deciding quantity:**
  - the operator's behaviour: rejecting taps narrows the support and raises variance (rim variance 1.79 × U);
  - representation fidelity: R1 is quantized by CAR cells and, on LR3, by single-cell patches, so within-patch HIGH changes are invisible.

**9. Which suspected causes were distinguished, and which remain unresolved?**
- **Distinguished:**
  - encoding defect (excluded; Stage D bitwise checks);
  - utilization (β per component);
  - correspondence against field statistics (the D control);
  - ECRO against generic light (G);
  - bias against variance (§9.3);
  - representation seams as a net harm (excluded at CAR seams: T / U 0.602, T / D 0.864);
  - reference precision (escalation; 14 / 14 SSS views qualified).
- **Unresolved:**
  - why the development states (F1–F3, SEQ_C) reverse T / G on transport_boundary;
  - the source of the R1-type variance at the sphere rim;
  - whether an explicit non-ECRO reflectance relation would explain the texture gain;
  - the cost of a fused realization.

**10. Is there evidence that the same hypothesis stays viable under a different realization?**
- **Evidence that the information is usable:**
  - The correspondence-dependent bias reduction on TB HIGH is resolved (T / D bias² 0.889 [0.803, 0.983]).
  - Whole-image T / D is resolved below 1 (0.903 [0.882, 0.924]).
  - The β pattern is consistent across all 12 realizations.
- **The net transport-boundary gain was lost to variance in this realization.**
- No realization that keeps the bias reduction with less variance, and none at lower cost, was built or tested. This is evidence about the present one only, not a recommendation.

## 13. Remaining limitations

- **Scope.** One controlled SSS fixture family (CAR1, with CAR2 for transfer) and one static practical scene (LR3, 640 × 360 decisions). No temporal or dynamic sequence, and no Main runtime. Fixture texture is patch-aligned by construction.
- **Capacity.** T and D have 217,762 parameters, G 216,988, U 216,214. T against D is capacity-matched. T against G and U is not (+774 / +1,548, 0.4–0.7 %).
- **Open regressions.**
  - Development states: T / G transport_boundary 1.061.
  - Sphere rim: T / U 1.174, variance.
  - SSS interior: 1.041.
  - LR3 texture and TB HIGH against G.
- **Excluded views.** LR3 LG00 and LG03 stayed unqualified after the one escalation and are excluded. Their visualizations in the package are descriptive only.
- **U baseline.** On the new sealed116 cameras U fails contract C in 2 / 6 realizations (silhouette −1.04 %, material boundary +1.27 %). WL115's thin-margin qualification does not carry over to these views. WL115's verdict stays as recorded for its own views.
- **VRAM budget overrun (disclosed).** In chain F the SSS and LR3 evaluations ran in parallel and reached 14.7–15.4 GB (one sample at 116 W, the thrash signature), above the ~12 GB budget, for about 10 minutes. LR3 evaluation items took about 10 s instead of about 5 s. Evaluation values are deterministic per seed and unaffected. Timing ran later, alone and clean.
- **Post-analysis.** The bias / variance decomposition and the β summary (§9.3) are descriptive and were written after the frozen analysis.
- **Cost.** It was measured on the unoptimised implementation. No faster realization was built (not in scope).

## 14. Reproducibility

- **Commits** (branch `Denoise_Reconstructor`):
  - `babc7fb2`: Stage E refinement.
  - `1e700f0e`: protocol draft with the criteria.
  - `f3b83d6f`: analysis and the final chain.
  - `21bdab9d`: visualization.
  - `a6d8b441`: protocol frozen before final training. sha256 `52b9b7279c9f747c98e86629041c62d72cf518faec340502b4772d9a2308eae3`, recorded in every final training log and in the analysis.
  - `7096c798`: analysis read fix.
  - `4f96f511`: escalation job.
  - The report commit follows this worklog.
- **Checkpoints.** 36 final models under `results/ecro_rep116/models/` (Main and Mac). Each log has the seed, descriptors, parameter count, base-init hash, losses, β, weights sha256 and protocol sha256. No non-finite step occurred in any run.
- **Evidence hashes.** `results/ecro_rep116/evidence_sha256.json`: 578 files (views, data, LR3 data, references incl. the replaced 32-block files, models, evaluation incl. pre-escalation items, Stage B / D / E, timing, analysis, visualizations). All 578 were re-hashed after the copy to the Mac and match.
- **Descriptor contract.**
  - `desc_r116.py` (SSS) and `stageB_lr3_r116.py` (LR3) define R1, R1D and edir.
  - `recon_r116.field` defines the field.
  - `protocol/rep116.json` holds `information_contract`.
- **Environments (Main, RTX 5080, Windows 11).**
  - SSS: Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.8.0+cu128 (`external/8dna26/.venv-cu128`).
  - LR3: the TransGI venv, Mitsuba 3.6.4.
  - Both run through `main/py116.cmd` and `main/pyl3_116.cmd`.
- **Commands.** `main/job_*.cmd` (chains R, T and F, the lanes, evaluation, post-analysis and escalation), deployed from committed code by `main/deploy116.sh`. Descriptive post-analysis: `python decomp_r116.py` (Mac, numpy).
- **Seeds.** Realization k uses U_k's seed (SSS 114,900,001 + k; LR3 115,900,001 + k). Evidence seed families (`common_r116.FAMILIES`): dev 1,162,000,000, ref 1,164,000,000, eval 1,165,000,000, timing 1,166,000,000. They are 1,000,000 apart and disjoint from the executed Stage B / D ranges and from WL113–WL115.
- **Reviewer artifacts:** [evaluation/116](../../evaluation/116/README.md).
