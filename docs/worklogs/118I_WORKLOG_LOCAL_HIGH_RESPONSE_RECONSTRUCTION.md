# WL118I — Local HIGH response reconstruction

2026-12-09 · `ecro_lr3_adapter` · LabServer69 · Stage B stopped for owner review

## Decision

The tested geometry-defined joint basis does not qualify at matched state cost. Four principal-reflector tests have qualified estimator precision. The source-linear projection is 18.77–24.21% worse than the best retained constant oracle, against the required 25% improvement. Both other-headlight non-regression checks fail. Spatial variation helps relative to a single parent constant. The within-bin angular hats recover little additional response. Changing the coefficient objective on the same basis recovers some intensity, with substantial residual error under both lights.

The result applies to one compact basis and its two coefficient constructions on the surveyed BMW27 support. It leaves open other positive local representations and how they might be generated within ECRO.

## Implementation Fact

The experiment uses the inherited BMW27 LR3 adapter, the same native parent/bin ownership and the physical event-2 interaction. The suffix trace accumulates scatter events 3–96. Camera throughput is applied once at readout. Full LOW ownership remains events 1–2. ER, Single/Global, geometry coupling, training recipes and the sealed final set retain their existing contracts.

### A. Constant controls, then a frozen basis

The retained queries contain 576 development states at yaw 0° and ±4°, and 768 evaluation states at yaw ±8° and ±12° (384 principal reflector and 384 other headlights). Both lights use the same surface states. The four WL118F per-light query reference replicas use 2,048 spp. The Stage A controls use each development replica separately to fit an RGB constant using population weight times throughput squared. Nonnegative targets and weights make the weighted means nonnegative. Evaluation reads the constants only where the development address exists. It compares an independent physical area/solid-angle constant, the development fit and a geometry-only depth split of the same 8×8 tangential address. The depth plane is the midpoint of the parent bound on the omitted axis.

### B. Surface and angular weights

The native parent and angular bin select a local table. For each parent, fixed barycentric points on clipped triangles provide the candidate node locations. Farthest-first selection in `u(x) = [(x−center)/scale, 0.25 n_geo]` provides eight stored nodes. Center and scale come from the parent geometry. Each spatial weight `g_i` is a normalized `exp(−d_i²/h²)`, with `h` equal to 0.65 times the median nearest-node distance. The four angular weights `b_j` are bilinear corner hats on the native equal-solid-angle bin coordinates. Readout preserves the native bin boundaries. The live lookup clamps 33 of 1,344 queried within-bin coordinates.

The joint weight `φ_ij(x, ω) = g_i(x) b_j(ω)` is nonnegative and the 32 weights sum to one. The reconstruction `Ĥ(x, ω; s) = Σ_ij φ_ij(x, ω) a_ij(s)` is a convex combination of nonnegative RGB coefficients. The physical projection estimates `a_ij(s) = ∫ φ_ij H_s dμ / ∫ φ_ij dμ`, where `μ` is the physical surface-area × solid-angle probe measure for the retained parent/bin. Fixed sampling and source-independent normalization give linear source response and exact zero for a zero source. Qbin integrates the angular hats to ¼ each, keeping position fixed. Qexact uses the recorded live directions.

The same Gram matrix and RGB moments give four restrictions and one diagnostic. C pools all moments into the parent constant. S pools angle into eight spatial coefficients. A pools surface position into four angular coefficients. J keeps the full tensor product. Jfit solves nonnegative weighted least squares per source and RGB channel on the same 32 weights, with the frozen `1e−8` diagonal ridge scale and no camera-image fitting. A per-source positive fit has no guaranteed source superposition and cannot qualify the runtime projection.

## Measurement

Population-weighted relative RGB RMS is the square root of the ratio of cross-replica residual energy to cross-replica reference energy, with negative numerator estimates clamped at zero. Prediction and target noise each have to be at most 15% of the physical RMS. Stage A additionally requires 70% reference-energy support for a primary constant-fit claim. Stage B requires at least 25% reduction vs the best qualified retained constant for each light/readout, at most 10% other-headlight Qbin regression separately for both lights, full address support and persistent state at most 105% of retained 8×8.

### Constant controls

The depth split separates 274/301 principal collision pairs and 88.13% of their point-source energy. Observed address rows increase from 434 to 508. The full RGB upper bound is 1,712,640 bytes, double the retained 8×8 RGB payload. Matched only to the 232 principal evaluation states with both fitted constants available, projected-cell fit → depth split RMS is 0.752→0.640 and 0.819→0.640 for native Qbin/Qexact, and 0.676→0.642 and 0.720→0.589 for point Qbin/Qexact. Across the four primary comparisons the development-only 8×8 fit covers 52.56–58.46% of the reference energy and the depth fit covers 41.43–46.53%. The supported subset can inform interpretation. It does not establish the population-wide best achievable constant.

The authenticated WL118H 4×4×4 control separates 282/301 pairs with 94.91% point-source collision energy covered. Its point Qbin RMS went from 0.716 to 0.704 as the tangential grid also changed. The exact-position Qbin-vs-live discrepancy remains 0.336 native and 0.346 point. The targeted native 8×8 Qbin RMS remains 0.703 at −35.01% bias. The WL118H event-6 tail sample was physically reproduced there, with complete tail convergence still open.

### Joint basis and attribution

| Light and readout | C | S | A | J | Jfit | Retained 8×8 | Retained 4×4×4 | J change vs best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native Qbin | .928 | .858 | .928 | .858 | .798 | .703 | — | +21.97% RMS |
| Native Qexact | .933 | .873 | .933 | .872 | .817 | .734 | — | +18.77% RMS |
| Point Qbin | .935 | .875 | .935 | .874 | .829 | .716 | .704 | +24.21% RMS |
| Point Qexact | .939 | .887 | .939 | .886 | .844 | .743 | .737 | +20.24% RMS |

The retained point parent RMS is .935 Qbin and .939 Qexact, consistent with the new C control. The native 4×4×4 was not run. Maximum primary J prediction noise is 3.15%, maximum reference noise is 8.25%, and maximum Jfit prediction noise is 8.05%. Four independent 4,096-draw banks cover all 64 surveyed parent/bin rows per light. The targeted extension rule did not trigger. Each bank preserves all contributions, including its recorded maximum. Point-light projection banks contain maxima of 8.123, 0.123, 0.449 and 0.340 in raw per-path RGB sum. This variability does not invalidate the measured estimator precision and leaves asymptotic tail convergence open.

**Spatial/angular interaction.** The interaction, defined as `(RSS_S + RSS_A − RSS_C − RSS_J) / E_ref`, is −0.000041 / +0.001548 for native Qbin / Qexact and +0.000096 / +0.000254 for point Qbin / Qexact. At the live direction spatial reconstruction cuts RMS from .933 to .873 native and .939 to .887 point. Angular-only RMS changes from .9334 to .9327 and .9395 to .9388. Qexact J improves over S by .0017 native and .0008 point. Qbin angular terms analytically average to ¼, while weighted projection can put slightly different coefficients on the four corners. The near-zero measured Qbin differences reflect that construction and finite sampling.

Other-headlight Qbin RMS rises from .193 to .339 native and .169 to .271 point. On the 282 principal states whose collisions WL118H separated, J Qbin is .859 native and .884 point, vs .755/.777 for retained 8×8 and .720 for retained point 4×4×4. On 83 noncolliding principal states J is .854 for both sources, vs .604/.575 for retained 8×8. The large residual remains on both strata.

### State and instrumentation

One RGB table uses 25,344 bytes for C, 202,752 for S, 101,376 for A and 811,008 for J. S and J add 7,128 bytes of spatial metadata. For J, 67,584 RGB rows cover the 33 surveyed parents across 64 bins. The total of 818,136 bytes is 95.43% of the measured 857,310-byte retained 8×8 state on the same parents. WL118H's 4×4×4 used 84.81% of the retained 8×8 budget. Gram, RHS and mass accumulators use 589,824 bytes per bank in float64. This accumulator count excludes feature batches, the renderer and scene memory. Initial geometry-layout construction took 0.145 s after setup. The eight bank sampling measurements range from 48.12 to 53.78 s, with four concurrent workers. The five-second GPU samples peak at 6,943 MiB of 24,576 MiB system-wide. Deployment latency, incremental edits and generator cost were not measured.

### Physical contracts

All 1,344 inherited addresses resolved and every query's joint weights were nonnegative and summed to one within the fixed tolerance. Eight addresses with 256 matched proposals each gave exactly zero under zero input. For two positive point sources the projection normalizers were sample-identical and superposition relative L1 was 1.82e−8. The independent matched camera event-partition check was exact across E1, E2, the HIGH subtotal and all recorded depth buckets through event 96. The probe is a local linearity and event-ownership regression. It does not qualify complete scene fidelity or reuse.

## Observation

The independent principal-reflector overlays show the source-linear J prediction missing intensity in the brighter measured states at both yaw signs. S makes the visible difference from the highly averaged parent response. A changes very little at these poses. Jfit recovers some of the brighter areas, alongside persistent blue signed residual and some localized overprediction. The comparison uses sparse real query centers and a muted historical render matched by camera. The measured layouts receive no full-frame qualification from these overlays.

The archived BMW27 +8° headlight crop carries 86.16% E1, 1.36% E2 and 12.49% HIGH. Its physical HIGH includes internal reflection structure. The WL93E G010 planar checker shows physically qualified E2 sharpness with 71.91% of ROI energy in E2. G010 HIGH remained precision-limited, with no learned G010 result. The historical learned planar plate uses S1. See the [visual review](../../evaluation/118I/index.html) and [rendered PDF](../../evaluation/118I/index.pdf).

## Interpretation

The coefficient objective contributes to the deficit. Jfit reduces J RMS by 4.67–6.95% and raises the predicted RGB share of the reference on every primary test. KKT residual is at most 6.16e−16. The same basis with this improved, converged fit still has 0.798–0.844 RMS and still trails the constant controls under both lights. The measured limitation is therefore the combination of broad spatial weights and limited within-bin angular variation on this support, together with shrinkage from the averaging projection. The compact state meets the byte budget. The experiment cannot separate a universal basis-capacity floor from the distribution of offline physical probes, and the best-fit control has no established source-linear implementation.

## Unresolved Question

The cost and fidelity of a source-linear representation that retains the concentrated spatial and angular response remain open. The certified capacity of the original constant layout over all evaluation states also remains open due to development support. Stage C full-frame BMW27, LR3, new sharp controls, an independent image-forming event-3+ fixture, rigid-edit correspondence, rebuild and reuse are ineligible. Stage D generator compatibility, update efficiency, training, checkpoint/evaluation comparison and learned independent fidelity are ineligible.

## Architecture Verdict

| Claim | Verdict |
| --- | --- |
| Native constant-basis sufficiency | Retained averaging inadequate on the sampled principal reflector. The full best-fit constant capacity remains unresolved. |
| Local reconstruction capacity | Limited recovery in this family. The probe-measure positive fit retains substantial error. |
| Spatial fidelity | Improves relative to a parent constant. Fails against the retained spatial control. |
| Angular fidelity | Limited incremental recovery at the actual camera direction. |
| Joint physical HIGH fidelity | Fails the four precision-qualified Stage B comparisons and both other-headlight tests. |
| Matched-budget efficiency | Byte gate passes. Fidelity at that state cost fails. |
| HIGH-owned reflection preservation | Not run in WL118I. Historical ownership context retained. |
| Physical and reuse contracts | Local address, event ownership, nonnegativity, zero and source superposition tested. Rigid reuse and rebuild not run. |
| Generator compatibility and learnability | Not run. |
| Overall candidate eligibility | `STOP_STAGE_B_INSUFFICIENT_JOINT_FIDELITY`. Ineligible for C/D, no adoption. |

## Reproducibility

Protocol A was frozen at `cc61aa53`; code and checksums at `26ea431b`. Basis, candidate and stop rule were frozen at `48e3f84c`; physical code landed at `316a864d`. Experiment lineage starts at WL118H close `618d5804`. The [retained-input ledger](../../experiments/ecro_high118i/protocol/retained_inputs.json) pins the raw inputs. The output package records [earlier artifact authentication](../../evaluation/118I/authentication.json), [actual launches, environment and raw hashes](../../evaluation/118I/resource_and_provenance.json), [contract evidence](../../evaluation/118I/contract.json) and [export hashes](../../evaluation/118I/manifest.json).

Amendment 1 (`b69a0914)) corrected the precision of geometry-weight arithmetic after the first launch stopped before new physical draws. Partition deviation in FP32 was 1.1920929e−7 against a fixed 1e−7 threshold. Float64 arithmetic uses the same stored FP32 coordinates and leaves the threshold, support, basis and seeds in place. Amendment 2 (`9be3410e)) passed the frozen layout into the separate contract probe call after the prior invocation was started with the argument missing. The failed call and status were retained. The resumed chain reused every completed sampling bank and analysis result. Neither amendment changes a scientific gate.
