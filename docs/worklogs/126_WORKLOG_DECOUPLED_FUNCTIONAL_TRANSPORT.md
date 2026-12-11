# WL126 — Decoupled Functional Transport

## 2026-12-11 KST · Owner scope and prospective freeze

This regular architecture batch asks whether ECRO can transport a joint spatial-angular field on its original geometry relations without reducing the field to scalar Bq and E1. WL126 is available in the local branches, tracked history and worklog registry. The owner designated the existing `ecro_lr3_adapter` branch and the local CUDA workload uses the RTX 5080. Base revision `4515a0d6`. Results go to `results/dft126`, with reviewer material under `evaluation/126`. The original WL125B path, geometry, checkpoints, raw data and reviewer package are comparison evidence.

The H2 plan separates physical response, representation and geometry addressing. WL115/116/116B establish the importance of angular and joint support near contact and the difficulty of passing an economical joint form. WL117/118 delimit runtime savings and global generator dependencies. WL119B–122 distinguish optical-domain response from exported state and establish earlier focused transport controls. WL123–125B delimit source and output information loss and leave the scalar composition problem open. This design uses actual pinned relation addresses and reproduces rather than edits the native geometry path.

### Physical port comparison

Outgoing field coordinates are normalized patch surface coordinates (u,v), the **actual** patch-frame cosine (z), and periodic azimuth (phi). The fixed reference support is true-front and geometrically valid. Fitted coefficients expand outgoing linear RGB radiance. No physical path is represented by a new patch or angular geometry address. The physical acquisition uses the original sender event and analytic pin for SSS, and original ER one-event trace for the glossy room. The original 64-bin/8-ray map is asserted before labels. Physical data from outside the parent-center horizon are admitted wherever the pointwise surface faces the ray. For the SSS sphere the lowest angular ring uses the inherited WL115 U range ([-1,1/4]), stratified into physical positive and negative cosine ranges with the appropriate solid-angle weights. Rectangle and sphere chart coordinates follow the corresponding native patch parameterizations.

The 64-scalar A0 control uses conditional means of the common acquisition. A1 uses real spherical harmonics through degree 7 across the patch. A2 uses spatial-only bilinear tents. A3 couples multiple independent spatial modes to SH, both exactly the 64-scalar logical budget and a larger 324-scalar comparison. A4 compares local joint piecewise-linear tensor tests on ((u,v,z,phi)) with 81 and 441 amplitudes per original angular cell. The lowest A4 bin continuously maps the negative patch-frame cosine to its first half and the positive part to the second. These are *representation* coordinates. The relation discovery and exact count of rays per geometric cell are unchanged. Upper local states cost 62,208 and 338,688 bytes per RGB patch as FP32 storage.

Projection of SH and spatial controls uses the normalized empirical Gram in the explicitly weighted area×solid-angle measure. Orthogonality on a full sphere is never assumed on accepted true-front or cosine-weighted coordinates. Signed outputs are recorded unmodified. Positive local amplitudes are fitted with a bounded 48-step projected quadratic oracle anchored to the measured bin mean; its readout is positive, homogeneous and additive in the coefficients. This fit does not serve as a learned model. Independent construction and held query point sets use different seeds. A separate holdout uses actual native pinned rays and independent stochastic means. Stress coverage and floor/Box B non-regression are judged independently. The dielectric control plots inherited sphere/lens Fresnel footprints without adding internal dielectric transport. It reports each basis's spatial quotient on a Lambertian room surface illuminated by a concentrated footprint.

### Composition and later stages

If a joint port meets both SSS and sharp ER requirements, the next gate compares evaluated Bq at actual sender coordinates, weighted receiver moments and a compatible Gram conversion on exactly the original native rays. A denser estimator is diagnostic and has separated physical/outgoing and delivered-state terms. The receiver treats physically equivalent direct and delivered incident fields according to the same intrinsic rule. Only a qualified composition admits learned sender or receiver development. The intended learned family allows output shape to change with the incident field on an independent coefficient space. A matched rank-constrained basis-space operator is the control. The projected scalar source and native Q/P would remain a separate parallel branch. Camera HIGH, actual edit and full runtime lifecycles are gated on the learned physical result. Future nonlocal optical-domain response may map different input and output patches, with unchanged external port ownership. It is deferred.

Numerical thresholds, budgets, scope and gates are in `experiments/ecro_dft126/protocol126.json`. Small development checks caught a Dr.Jit equality mismatch in the ER geometric query and showed sparse high-order unconstrained local fits to be underdetermined. The physical query uses explicit array equality and the local comparison uses a positive amplitude fit with a fixed spatial-angular ladder. The development samples are separate from the primary budget.

## 2026-12-11 KST · Amendment 1 and Stage B freeze

The Stage A physical acquisition, fits and verdict passed on the original freeze. The optical-only command failed after the contract JSON was written because its CLI omitted the root argument to the footprint writer. Amendment 1 passes that argument and reruns the unchanged controls and footprint. Neither the port definition nor Stage A evidence and gate changed.

Stage A admits the positive bin-local A4 (441 amplitudes per address). Stage B locks that outgoing table and evaluates a single external flight. The receiver takes 16 coefficients comprising four spatial test functions times real SH through degree one. Compute moments under the original cosine-weighted measure and use a separately sampled FP64 Gram for expansion. The renderer's Lambertian coefficients apply the next response with the same four spatial test functions. Their linear span is in the receiver basis, permitting separate tests of numerical conversion, pointwise incident reconstruction and physical response. B0–B3 cross physical or frozen functional outgoing with dense or native geometry. The scalar comparator broadcasts the native bin-mean incident state across each parent patch. Select receiver patches by geometry reachability and material class. This is a favorable-support test and the response is component-level. Two independent dense halves and a nested convergence check are fixed in protocolB126.json. Native candidate rays stay at eight. Dense reference uses the same visibility and existing physical estimand. Actual integrated camera and geometry-edit lifecycles are still conditional.

## 2026-12-11 KST · Stage B failure attribution

The frozen Stage B gate returned STOP_NATIVE_COMPOSITION. C and D remain ineligible. A post-freeze Stage B diagnostic replays the same seeds, sample banks and physical laws. For each receiver action, it accumulates the dense physical contribution on the exact receiver patch/bin/sender patch keys observed in the eight-ray table. If D is the full dense physical action, A is its observed-key subset and N is the physical native action, the difference N−D resolves into the signed within-key quadrature term N−A and the omitted contribution −(D−A). Replaying and comparing D/N to the stored arrays checks provenance. This diagnoses the already recorded result without changing the selection or gate, changing candidate rays, or running downstream training.

### Measured outgoing capacity

The current WL125B implementation still sends scalar Bq and receives scalar E1. Its ring-shared gains, frozen substitutions and matched refits are historical anchors. WL125B's 28.18% SSS and 58.59% glossy scalar projection diagnostics used different pinned cohorts and replay conditions. They are neither gate thresholds nor the paired A0 arm here. WL126's A0 is the physical conditional mean on the same independent construction field as the functional arms. No learned weights are used for these comparisons.

Relative L1 is pooled |estimate − reference| / |reference| in linear RGB, with each query's declared measure. Pinned counts for the stress cohorts are 3,583, 3,841, 2,330 and 2,416 for N5, N7, E2 T0 and T1. Independent valid counts are 56,857, 56,900, 81,792 and 81,793. Every tested relation graph reproduces the original 650,240 slots (1,270 parent patches × 64 × 8); compare the full hit array and outgoing address on every active ray. Frames and unit directions agree within 5e-6. The two SSS physical halves differ by 6.26–6.73% pinned and 9.20–9.41% independently. E2 is deterministic for a fixed endpoint. Independent sample variance in the later flight is measured separately. The SSS construction and independent probes record zero origin/floor violations.

| Port | Coefficients per patch/channel | N5 SSS pinned / held | N7 SSS pinned / held | E2 T0 panel pinned / held | E2 T1 panel pinned / held |
|---|---:|---:|---:|---:|---:|
| Native scalar A0 | 64 | 36.77 / 38.13% | 45.86 / 43.78% | 83.85 / 85.75% | 84.29 / 85.41% |
| Patch-wide SH7 A1 | 64 | 36.45 / 37.00% | 45.59 / 42.78% | 182.28 / 170.65% | 191.61 / 171.11% |
| Spatial-only A2 | 64 | 21.11 / 25.63% | 23.26 / 28.71% | 224.67 / 174.51% | 237.03 / 175.26% |
| Spatial × SH A3 | 64 | 9.21 / 12.03% | 9.99 / 13.55% | 228.36 / 201.15% | 250.96 / 201.81% |
| Spatial × SH A3 | 324 | 5.19 / 7.64% | 5.99 / 8.70% | 205.55 / 187.60% | 226.28 / 188.12% |
| Local joint A4 | 5,184 | 6.35 / 10.13% | 7.30 / 11.25% | 31.29 / 44.53% | 41.01 / 45.11% |
| Local joint A4 | 28,224 | 10.05 / 12.82% | 11.20 / 14.61% | 16.82 / 16.60% | 13.93 / 17.90% |

The spatial-only arm helps SSS substantially more than angular-only SH. At equal storage the joint arm improves further, which supports retaining direction dependence conditional on surface position. SH smears and rings outside the glossy peak. The two tested joint SH arms have 44–68% negative radiance mass relative to the physical RGB magnitude on panel queries. The local 441-amplitude port is the only arm admitted. Positive reconstruction and lower panel error trade off against worse SSS fidelity than the smaller local arm. Below the parent-frame horizon, physically admitted SSS flux accounts for 1.59–2.17% on pinned sphere rays and the selected arm lowers error from 29.72–46.74% to 22.12–29.24%. Among the Box B and floor controls the selected port improves pinned fidelity in all cases. N5 Box B improves from 7.71% to 0.24% and N7 from 14.19% to 0.49%.

Controlled constant relative error is below 9.1e-7, exact zero holds, and coefficient superposition error stays below 4.6e-7 over all arms. The synthetic smooth angular field favors SH7 over A0 (0.38% versus 6.90%). The local 441 port has 25.46% error on the shifted sharp toy field and 80.43% on the discontinuous joint shadow. The cosine-weighted dual-basis replay error is 1.4e-14 on its representable synthetic field. The raw Gram condition for that separate diagnostic basis is 8,614. Full-domain nonnegative learned transport, passivity and reciprocity are outside the active gates.

Both inherited sphere/lens footprint inputs use the same original incident patch and bin 51. The two unit-energy inputs have different within-bin position and angle. They produce concentrated, shifted room footprints. Physical halves agree to 0.81–1.42%, with total outgoing footprint flux within 6e-9 of unit flux. Native scalar and angular-only SH have 153–177% footprint L1. A4's spatial quotient remains at 91–155%. The higher spatial-resolution 8×8 control improves to 15–66% while introducing 3.1–13.7% negative mass. The close total energy hides residual footprint shape and displaced mass. This component result keeps concentrated optical response as an unresolved representation requirement.

### Measured composition and binding limitations

A functional outgoing expansion is evaluated at each exact sender endpoint. Paired arms accumulate receiver basis moments at the corresponding receiving point and direction, then apply the independently built FP64 cosine-weighted Gram. The scalar comparison uses scalar Bq replay followed by native-bin receiver means. The functional B2/B3 communication has no such collapse. The physical downstream law is the qualified Lambertian material's RGB albedo divided by pi applied to the four integrated spatial probe responses. This is the same physical law on every arm. It does not test learned equivalence of direct and delivered incident inputs. There is no functional source encoder, learned sender/receiver or integrated renderer in this implementation.

| Case | Independent reference split | Scalar native | B1 physical native | B2 functional dense | B3 functional native | Stress result |
|---|---:|---:|---:|---:|---:|---|
| N5 | 5.72% | 39.94% | 39.06% | 0.80% | 38.87% | Fail |
| N7 | 1.68% | 34.22% | 13.67% | 1.01% | 14.50% | Pass |
| E2 T0 | 10.48% | 96.21% | 91.03% | 1.05% | 89.97% | Reference-limited |
| E2 T1 | 9.41% | 87.86% | 77.03% | 1.31% | 79.17% | Fail |

The physical-next-response metric compares all arms to B0, the dense physical action. B0 has zero error by construction. Nested 64-to-128 moment discrepancies are 2.15%, 1.76%, 6.26% and 4.33%, respectively. Physical SSS draw noise alone contributes at most 0.92% to the integrated stress action in the dense banks. The opaque controls pass in all fixtures. Their dense splits are 0.72–1.44% and B3 error is 10.91–13.42% versus scalar 18.64–28.02%. The exact outgoing control B1 already incurs the binding error on N5 and E2 T1. Dense B2, using the same frozen coefficients as B3, agrees to 0.80–1.31% on the diffuse action. Aggregation can cancel pointwise outgoing residuals, so near-exact integrated action does not imply near-exact outgoing or incident radiance.

The post-freeze replay reproduces dense B0 to below 1.5e-7 relative L1 and the matching native B1 to array tolerance. On N5 / N7 / E2 T1 the dense Lambertian action omitted by missing receiver patch/bin/sender patch keys is 23.65% / 8.55% / 29.51%. Error within the keys seen by native rays is 40.85% / 13.42% / 65.44% relative to total dense action. Net overestimation within sampled keys partly cancels the omitted flux. E2 T1 physical native bias is only −4.86% while spatial-probe L1 is 77.03%. The measured absence is a property of the realized sample table; the dense hits indicate physical geometric reachability. Shape and coverage vary across fixtures. The E2 T0 descriptive split remains above the frozen limit.

Using the compact receiver basis is a separate limitation. Even the dense physical B0 loses pointwise incident structure (153–230% relative L1 on qualified stress held banks) and has 12.6–15.4% signed-negative share of absolute reconstructed radiance. Gram decoding reproduces the integrated spatial tests to below 1e-6 relative error because they lie in the expansion's span. That agreement does not qualify a receiver for directional incident queries. The FP64 receiver Gram condition is 319.24. Native lit matrices have full numerical rank 16 in the qualified stress receivers, with worst weighted-design condition around 375–1,146. The E2 T0 descriptive case has an 8–16 lit rank range. Matrix rank, lobe coverage and accurate quadrature are different criteria.

### Engineering and verdict

The Stage A selected outgoing state uses 338,688 bytes per FP32 RGB patch, 441× the 768-byte native scalar state. Uniform allocation to 1,270 patches would use about 410 MiB for outgoing coefficients alone; this is an extrapolation. The measured 15–19 selected patches use 4.84–6.14 MiB for the fitted state. The selected fit takes 0.41–0.53 s, with 18.7–24.4 ms to evaluate all pinned and independent held queries per fixture, and 38.0–39.0 MiB measured peak allocation increase above the already resident input arrays. Stage B diagnostic case times are 2.65–15.46 s including dense physical reference, fitted reads and probes. These are isolated costs. No production transfer time, total peak, generator cost, update savings or render throughput was established.

| Verdict requested | Disposition within WL126 |
|---|---|
| 1. Independent functional port viability | Supported for the selected outgoing physical port on the four qualified Stage A cases. The tested compact incident expansion remains inadequate for independent pointwise reconstruction. |
| 2. Joint spatial-angular representation adequacy | Conditional. Local A4 qualifies for the default real-scene sender tests. Narrow synthetic shadow and dielectric footprint errors remain substantial. |
| 3. Patch-wide SH utility | Conditional. Joint XY × SH helps held SSS and several diffuse controls. Tested patch-wide SH families fail sharp ER fidelity and positivity. |
| 4. Native relation support adequacy | Unsupported for the tested stress goals. N5 and E2 T1 fail under qualified precision with exact physical outgoing. N7 passes and E2 T0 is precision-limited. |
| 5. Functional composition | Unsupported on the original rays for the tested combined protocol. Dense diagnostic composition supports the narrowly integrated Lambertian response. |
| 6. Learned sender/receiver response | Not evaluated. Stage B stop. Operator-family, supervision and learned generalization are open. |
| 7. Need to replace rank-16 | Not evaluated. No compatible learned rank-constrained comparison was admitted. |
| 8. Actual HIGH fidelity and structured artifacts | Not evaluated. Patch-field and action residuals address physical components. Camera LOW, Event-3, Q/P tail, HIGH and LOW+HIGH comparisons remain unrun. |
| 9. Geometry-edit reuse | Not evaluated. Fixed geometry probes at E2 T0/T1 are different conditions; no incremental rebuild, cache invalidation or frozen-weight transfer claim follows. |
| 10. Engineering and runtime feasibility | Inconclusive for integration. State memory and component probe timings are measured. Learned generation, lifecycle costs and benefit remain open. |

The evidence supports the ability to retain spatial-angular structure at the outgoing ECRO interface. It identifies native relation sampling and receiver projection limits in the implemented composition, and stops under the frozen Stage B rule. Source encoding, learned intrinsic response, state-only geometry-edit reuse, camera readout and native global-tail adequacy remain unresolved. Historical WL123–WL125B evidence keeps its original scope. No production path or shared renderer changed, so focused contracts and physical matched comparisons replace broader production regression for this batch. There is no LR3 transfer or new internal dielectric transport.

### Reproduction and review

- Historical base 4515a0d652cba1ddb49b68b8531f1265198a4e80. Stage A freeze 0acdf0990530b8878b73acd53da9d055698765b9. Amendment 1 and Stage B freeze 885fe417e1718d4fb77007a6fb77194d0239c744. Candidate close-out is the commit carrying this Worklog and reviewer package.
- Local Windows host build 26300, NVIDIA GeForce RTX 5080 (16,303 MiB, driver 610.88), Python 3.11.9, Torch 2.8.0+cu128, CUDA 12.8, Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, NumPy 1.26.4. Physical RGB and outgoing coefficient fitting are FP32, with FP64 receiver Gram, dual checks and optical accumulation.
- Execute the following from the repository root with the local CUDA environment. The runners write under results/dft126/primary and skip already complete case artifacts. Use a fresh output directory for a fresh replay. The protocol files and runner code contain the seed schedules, split membership, source selectors and sample counts. No trained checkpoint was loaded.

```powershell
$wl126Py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
$wl126Results = 'results/dft126/primary'
& $wl126Py -u experiments/ecro_dft126/physical126.py $wl126Results
& $wl126Py -u experiments/ecro_dft126/measure126.py $wl126Results
& $wl126Py -u experiments/ecro_dft126/controls126.py $wl126Results
& $wl126Py -u experiments/ecro_dft126/couple126.py $wl126Results
& $wl126Py -u experiments/ecro_dft126/coverage126.py $wl126Results
& $wl126Py -u experiments/ecro_dft126/plots126.py $wl126Results evaluation/126
```

Fitted arrays, physical banks, geometry and plot arrays remain local under `results/dft126/primary`. Full measurement and gate JSON is also available in the committed reviewer [evidence snapshot](../../evaluation/126/evidence.json). The [provenance index](../../evaluation/126/provenance.json) hashes the input protocols, reused physical configuration, code and local raw artifacts. The [review HTML](../../evaluation/126/index.html) and [A4 PDF](../../evaluation/126/index.pdf) show the same numerical evidence, patch-space maps, signed/absolute residuals, receiver profiles and optical footprint crops. The HTML prints to PDF using local Edge headless, and all PDF pages were rendered with Poppler for visual review. Historical artifacts and the separate user change to the WL116B shell script are preserved.
