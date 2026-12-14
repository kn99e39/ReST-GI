# WL118H — Surface-address Disambiguation and HIGH Fidelity Qualification

2026-12-09 KST · `ecro_lr3_adapter` · bounded WL118G follow-up.

**Decision.** `STOP_STAGE_A_INSUFFICIENT_POINT_GAIN`. The 4×4×4 layout separates 282 of 301 established principal-reflector collisions, but its qualified point-source bin RMS improves from 0.716 to 0.704, below the frozen 25% relative improvement criterion. The independent native-source audit qualifies the retained 8×8 estimator after resampling one address. It does not establish native-source 4×4×4 fidelity. B, C and D are `NOT_RUN`.

## Implementation Fact

HIGH retains camera events 3–96. LOW, ER, geometry coupling, parent relations, Single/Global ownership, the learned objective, the 64 native angular bins and scene adaptations follow the inherited contracts. Stage A is an oracle study with no deployed layout. The local coefficient estimates the uniform-area × uniform-solid-angle mean over the geometric cell and native bin. The angular response is zero outside valid geometric and shading support. The point estimator compares the parent, the retained direct 8×8 and the new direct 4×4×4 on the same 384 principal and 384 other-headlight held-out query identities. Four original WL118F 2,048-spp replicas give both live-direction Qexact and fixed-position Qbin. The point-source 8×8 uses four authenticated WL118G 3,072-spp replicas. The parent and volume use four new independent 3,072-spp replicas each. The fixed extension was ineligible because all primary comparisons qualified. [Frozen protocol](../../experiments/ecro_high118h/protocol/stage_a.json)

Geometry establishes the cells before radiance. Surveyed parent extent and source primitives fix the address, clipped triangles conserve parent area, and half-open ownership assigns coplanar pieces once. The survey traces only addresses reached by the frozen cohorts. Full state comparison counts all occupied spatial cells of all 33 surveyed parents, with 64 angular coefficients per cell. The re-created 8×8 query partition has a one-to-one mapping to WL118G's retained row IDs.

## Measurement

### A1–A2 — Geometry disambiguation and matched-budget projection

All 1,344 surveyed states (including development and evaluation) have exact address support across the three layouts. The 4×4×4 separated 93.69% of 301 independent known collision pairs, representing 94.91% of the point-source physical bin energy carried by the collision cohort. Both arms have 64 maximum spatial cells per parent. Occupied RGB coefficients differ because geometry intersects different subsets of the two grids.

| Layout | Occupied cells | RGB coefficients with all bins | RGB bytes | Lookup metadata bytes | Geometry build |
|---|---:|---:|---:|---:|---:|
| Parent | 33 | 2,112 | 25,344 | 1,287 | 1.65 s |
| 8×8 | 1,115 | 71,360 | 856,320 | 990 | 3.27 s |
| 4×4×4 | 945 | 60,480 | 725,760 | 1,287 | 3.70 s |

Lookup bytes use per-parent occupancy and offset plus axes and bounds for the surveyed diagnostic representation. The volume uses **84.81%** of the projected arm's combined RGB and lookup state. Actual RGB rows observed by queries are 64, 434 and 349 respectively. This is a survey of occupied geometric cells, not a deployed state, readout, geometry-update or generator benchmark.

| Independent point-light queries | Parent Qbin RMS | 8×8 Qbin RMS | 4×4×4 Qbin RMS | 8×8 Qexact RMS | 4×4×4 Qexact RMS |
|---|---:|---:|---:|---:|---:|
| Principal, all 384 | 0.935 | 0.716 | **0.704** | 0.743 | **0.737** |
| Separated principal pairs, 282 | 0.945 | 0.778 | **0.720** | 0.802 | **0.737** |
| Still-colliding principal pairs, 19 | 0.930 | 0.712 | 0.780 | 0.696 | 0.755 |
| Principal with no measured collision, 83 | 0.915 | 0.575 | 0.662 | 0.642 | 0.735 |
| Other headlight, 384 | 0.491 | 0.169 | 0.222 | 0.255 | 0.285 |

The whole principal Qbin relative RMS reduction is **1.67%**, with 8×8 and 4×4×4 prediction RMS noise of 1.18% and 1.15% on the same reference, respectively. The signed Qbin energy biases are −41.66% and −41.25%. The 4×4×4 results on individual yaw −8°, +8°, −12°, +12° are 0.697, 0.728, 0.681 and 0.695 Qbin RMS on covered states. The fixed-bin empirical within-address variation is 0.767 / 0.543 / 0.456 for parent / 8×8 / 4×4×4. The 19 still-colliding witnesses retain a pair contrast of 0.739 relative RMS for their original endpoints. The complete 301-pair contrast remains 1.184. Improvements on separated states satisfy the sign test and the whole-principal gain fails the magnitude gate. [Point analysis](../../evaluation/118H/point_analysis.json) · [Actual query comparison](../../evaluation/118H/bmw_point_projections.png)

### A3 — Native source, targeted precision

The stored 3,072 proposals from parent 19251, bin 53, row 353 reproduce the archived table coefficient. Proposal 2922 contributes **98.88%** of that replica's RGB sum for the address. The matched symbolic instrumentation reproduces the five inherited HIGH buckets exactly. Its dominant event is **event 6 on `carShell__00__CarShellNew`**, with the native Beckmann rough-plastic alpha **0.01**. The throughput is approximately 0.512. The scene and independently queried emitter PDF are both 0.0954925, emitter distance is 2.768 m, and the sampled shadow segment is clear. Per-channel BSDF evaluation is roughly 59.2, giving approximately 1,270 RGB units per channel in the high-contribution proposal. The large value is consistent with a narrow glossy response to a valid emitter sample under native tracing, with no PDF mismatch or direct visibility failure observed. The event-by-event eager diagnostic differs by 0.0513% in the summed lane. The exact symbolic peak, which drives this attribution, has no such discrepancy. [Native path audit](../../evaluation/118H/native_path_audit.json)

Eight fresh independent 16,384-proposal banks use only that address. Each combined replica retains all 3,072 original proposals and pairs them with one bank from each fresh half. No other address or normalization changes. The original peak RGB sum across channels is 3,808.0. The highest new value is 8.172 across all 131,072 additional proposals. The experiment establishes the frozen replica precision criterion, alongside the explicit scope that a second event of the original size was not observed.

| Native-source 8×8 | Qbin RMS | Signed bias | Prediction noise |
|---|---:|---:|---:|
| WL118G inherited, precision-unqualified | 0.679 | +8.29% | 97.96% |
| Independent target half A | 0.706 | −39.17% | 2.99% |
| Independent target half B | 0.706 | −38.97% | 3.01% |
| Combined, retaining all archived samples | **0.703** | **−35.01% ± 3.76 pp SE** | **8.77%** |

The combined Qbin reference noise is 7.63%. The combined Qexact RMS is 0.734 with 8.40% estimate and 8.25% reference noise. Both comparisons qualify for the existing 8×8. The point comparison does not use this native reweighting. [Native precision analysis](../../evaluation/118H/native_analysis.json)

## Observation

- The separated cohort improves with 4×4×4, while the non-colliding principal cohort and other headlight regions worsen. Adding omitted-axis information consumes spatial resolution along the two axes that previously had eight cells each. Both effects coexist at the same maximum coefficient count.
- Qbin versus Qexact is 0.346 RMS on the same qualified point-source positions, independent of either spatial layout. The historical BMW27 native-source Qbin-versus-live value in WL118G is 0.336. The angle effect has its own evidentiary scope.
- Historical BMW27 raw camera frames separate E1, E2, HIGH and TOTAL. At the shown +8° headlight crop, physical shares are **86.16% E1, 1.36% E2 and 12.49% HIGH**. The sparse concentrated structure visible in the physical HIGH crop is substantially smoothed in the historical oracles. An E1-dominated total does not measure recovery of that structure. [BMW27 raw-render comparison](../../evaluation/118H/bmw_historical_components.png)
- The actual WL93E textured planar fixture gives **71.91% E2 and 27.99% HIGH** in the physical G010 checker reflection ROI. Against each material's uniform counterpart, physical checker Michelson contrast is **0.450 in G010 E2** and **0.287 in original S1 E2**. This is structure in E2 and the historical qualification is exactly-two-event reflection. The WL93E later-event G010 reference remains precision-limited. The frozen S1 learned comparison is kept at scope and WL86A's learned sharp-sender delivery failure and WL93D's coadaptation/attribution remain historical. [Historical planar raw-render comparison](../../evaluation/118H/planar_historical_components.png)

## Interpretation

Removing the demonstrated 2D collisions with this equal-maximum-budget volume grid is a real geometric intervention and helps on the separated subset. It is insufficient for overall physical response. Cost did not bind on the surveyed parents. Within-cell response variation and loss of resolution along the two retained axes both plausibly contribute to the remaining residual. The data test their combined trade-off for this one representation. They do not assign a causal percentage to each mechanism.

The native targeted run separates estimator qualification from fidelity. It retains the rare high-energy path and demonstrates a large residual even after the historical address's variance ceases to dominate the frozen noise check. The historical WL118G `STOP_STAGE_A_PRECISION` stays scoped to the data available then.

## Unresolved Question

Can a different geometry-derived address retain the useful spatial resolution within each surface while separating overlapping layers at a comparable state cost? A camera-independent chart, full native-source 3D projection, corrected full-frame HIGH, rigid update, learned-state compatibility and measured deployment economics remain unmeasured. No further candidate is selected here.

## Architecture Verdict

| Required verdict | Outcome |
|---|---|
| 1. Surface collision disambiguation | **Supported.** 282/301 pairs and 94.91% of collision-cohort point energy separate. |
| 2. Matched-budget spatial improvement | **Insufficient.** Qualified principal Qbin RMS reduction 1.67%, below 25%. |
| 3. Native-source estimator qualification | **Qualified for the retained 8×8.** Combined 8.77% estimate noise after targeted sampling. |
| 4. Corrected native-bin fidelity | **Insufficient on the 4×4×4 point diagnostic.** Qbin RMS 0.704 with −41.25% bias. Native-source 4×4×4 and corrected candidate NOT_RUN. |
| 5. Angular fidelity limitation | **Measured separately.** Principal point-source exact-position Qbin vs Qexact 0.346 RMS. |
| 6. Complete physical HIGH | **NOT_RUN.** Stage C is ineligible. |
| 7. Historical capability preservation | **Historical evidence retained.** Actual E1/E2/HIGH/TOTAL visual comparisons are included. New LR3, near-contact and checker candidate regressions NOT_RUN. |
| 8. Dynamic reuse | **NOT_RUN.** |
| 9. Focused learnability | **NOT_RUN.** WL118C/D negatives remain historical. |
| 10. Overall candidate eligibility | **STOP_STAGE_A_INSUFFICIENT_POINT_GAIN.** No Stage B candidate or C/D execution. |

## Reproducibility

- Freeze `20a57872`. Point tracing `cd2e5d58`. Native audit and target banks `d1e1c45b`. Resumable 69 chain and exact symbolic audit `6b3da65b`. Final whole-chain contract checks `ddf50d4d`. Chain process 65177 reported `COMPLETE_STAGE_A` at 22:14:11 KST. The initial eager-only instrumentation failed its tolerance and the original log is retained. [Execution amendment](../../experiments/ecro_high118h/protocol/amendment_1_execution.md)
- LabServer69, RTX 3090 24 GiB, driver 550.54.15, inherited BMW27 Mitsuba 3.8.0 / Dr.Jit 1.3.1. The point phase ran 126 s wall time, with new per-replica table timers totaling approximately 64.6 s for the parent arm and 47.0 s for the volume arm under concurrent jobs. The native target banks took 102.4 summed worker seconds and the matched audit 86.0 s. Peak 5 s whole-device sample was 12,150 MiB with concurrent phase workers. Diagnostic timings are distinct from deployment economics. [Resource and provenance](../../evaluation/118H/resource_and_provenance.json)
- Address and surface identity pass on all surveyed queries; per-parent physical area conservation is checked on all three grids. On the 4×4×4 diagnostic, two point lights superpose to relative L1 `4.15e-9`; zero emitter yields zero return, all values are nonnegative, and the inherited camera event buckets are bitwise identical to the matched split on the BMW27 control. [Contract](../../evaluation/118H/contract.json)
- WL118F and WL118G artifacts match all 35 entries in their committed manifests. Runtime query identities and reference/input hashes are pinned. The visual review provides actual retained historical frames and new conditional query overlays, with camera, geometry and source provenance. [Authentication](../../evaluation/118H/authentication.json) · [HTML review](../../evaluation/118H/index.html) · [PDF review](../../evaluation/118H/index.pdf)
- An independent local calculation from published arrays reproduced all six principal Qbin/Qexact scores and the four native mixtures, including the archived spike. All 44 raw checkpoint and log hashes and 18 reviewer artifact hashes verified. The four A4 pages were visually inspected with all six figures embedded.
