# WL118G — Surface-aware HIGH Representation and Projection Consistency

2026-12-09 KST · `ecro_lr3_adapter` · dependent follow-up to WL118E/F.

**Decision.** A0 resolved the missing-address problem on the inherited witnesses. A1 measures small changes from acceptance normalization and reversing onto another interaction. A2 verifies geometrically distinct layers at identical projected coordinates. The complete principal-reflector comparison remains precision-unqualified after the frozen Tier 1 extension. A3 and B–D remain ineligible. There is no new ECRO candidate.

## Implementation Fact

The study keeps the existing ECRO learned-HIGH objective, 64 native angular bins, LOW/HIGH accounting, native materials, ER/coupling ownership and parent-level relation semantics. The direct and reverse diagnostics start their suffix after the second event's local contribution. Their output is RGB camera events 3–96 after multiplying by the same prefix throughput. The retained physical references and the projected diagnostics remain separate from learned oracles and production state. No final-test view or checkpoint was used. [Frozen Stage A protocol](../../experiments/ecro_high118g/protocol/stage_a.json)

WL118E qualified the event-2 boundary on its inherited native semantics. WL118F stopped at `STOP_STAGE_A2` on its tested AABB hierarchy. Its precision-qualified principal 8×8 RMS was 0.744 (native) and 0.755 (point), with −32.38% native bias. Its 8×8 residual relative to the exact-position bin mean was 0.711 and 0.724. Its exact-position bin mean differed from live directions by 0.302 and 0.315 on the covered states. These remain frozen results. WL118F's independent LR3 address coverage was insufficient. The learned and rigid-edit stages remained ineligible. [WL118E review](../../evaluation/118E/index.html) · [WL118F review](../../evaluation/118F/index.html)

WL118G surveys the addresses touched by all retained development and independent evaluation query identities in the predeclared regions. The survey is an offline evaluation index. Each row is a native parent, native bin and 8×8 coordinate. It has an exact uniform-area sampler formed by clipping the native sampler triangles and recovering the original primitives in their authenticated stable order. Live-direction references, original reversed-probe estimates, and revised estimands use the same source geometry and physical scene. The independent estimates reuse the four authenticated WL118F tier-1 conditional replicas at the exact same positions. No samples were selected by radiance or used to design a camera-dependent layout.

The common bin coefficient integrates `L(p,w)` uniformly over the addressed surface area and solid angle within the existing bin. `L` is zero outside the actual geometric and shading support. `D` evaluates this quantity directly on the authored primitive with its barycentric coordinates and side. `DA` evaluates the identical direct response on the subset accepted by the native reverse probe and normalizes by the accepted count. `R` evaluates the suffix at the actual first-hit interaction reached by the native 2 mm reverse ray with its native 1 mm acceptance tolerance, using the same accepted count. This separates the estimand difference `DA − D` from changing the interaction `R − DA`. All three estimators share positions, directions and path-seed streams. `Qbin` averages directions at the actual query position over the same bin, and `Qexact` uses the actual direction at that point. While Qbin and a cell mean share angular measure, their spatial measure differs by design.

The aliasing test holds both projected coordinates and the native bin fixed. It checks whether another clipped primitive occupies that exact projected location at a depth at least 1 mm away. When a collision exists, it compares the two responses using paired directions, common suffix random numbers and independent replicas. Connectivity means shared mesh edges with nonzero overlap inside the addressed cell. First-suffix receiver identity is a path statistic that can depend on both the local frame and scene visibility.

## Measurement

### A0 — Support before tracing

Every declared stratum passed the 98% weighted geometric threshold at **100%**. All attempted exact-primitive reconstructions matched retained positions and shading normals to the reported floating-point precision. No extra conditional sampling was used to gain these addresses. The sharp fixture preserves its native untextured planar GGX analogue scope. [WL118G reviewer package](../../evaluation/118G/index.html)

| Scene | Independent evaluation regions | Supported states | Sampled parent/bin/cells across both splits |
|---|---|---:|---:|
| BMW27 | Principal reflector, other headlight | 384/384, 384/384 | 434 |
| LR3 | Sofa/cushions, flat floor | 288/288, 288/288 | 1,149 |
| Sharp analogue | Panel, distributed room/boxes | 192/192, 192/192 | 910 |

### Tier 0, contracts and precision extension

Each new probe bank has four independent replicas and 768 samples per surveyed key in Tier 0. The Tier 1 BMW27 extension uses 3,072 samples at the same keys and pairs with independent fixed seeds. Both tiers compare to the four authenticated 2,048-spp WL118F physical conditional replicas. The split keeps independent evaluation geometry and directions out of any layout decision. Cross-replica RGB cross-products estimate squared error, weighted by query selection probability and prefix contribution. Reported zero RMS may represent a negative unbiased squared estimate within noise. All signed cross-products are retained.

The Tier 0 native-source BMW27 projection estimates had up to 17.2% relative estimator noise against the bin reference. The paired endpoints also exceeded the 15% threshold in both lights. The point-source table comparison qualified independently and gave bin RMS 0.712 (`R`), 0.712 (`DA`) and 0.714 (`D`). It therefore supplies a measured negative control for the proposal that acceptance or reverse-hit reconstruction explains most of the spatial residual.

LR3 and sharp completed Tier 0. Native-source LR3 sofa bin RMS was 0.146 with reverse probes and 0.157 with direct projection. Its floor was 0.159 with either estimator. The flat sharp panel's bin residual is at the measurement floor after noise correction. Its live-direction residual remains a separate control. The historical near-contact and textured sharp capability have no new full-frame or candidate qualification.

The LR3 sofa and floor projections qualify under both sources. Sharp panel projections also qualify under both sources, with same-position bin-versus-live RMS 0.312 and 0.316. The distributed sharp point-light case has full addresses and excessive estimator noise, so it remains precision-unqualified. WL114D attributed the LR3 crease artifact to averaging across nearby second hits, often within 10 cm of the camera hit. The LR3 sofa stratum here covers the inherited sampled sofa and cushions as a whole. Its three projected-layer witnesses do not resolve the specific crease mechanism. WL115/WL116B's independent static and near-contact scopes remain separate.

The registered synthetic geometry verifies area conservation through clipping, source-primitive barycentric round-trip, edge connectivity and a two-layer same-projection collision. Sharp contracts retain bit-identical explicit event buckets across the inherited matched full trace and event-2 split. All arms are nonnegative and zero for zero emitters. Acceptance counts are independent of the light, and two point sources superpose with relative L1 at most `4.66e-9`. [Contract evidence](../../evaluation/118G/contract.json)

### Tier 1 projection and address evidence

In the independent principal-reflector native-source population, 98.54% of proposals pass the reverse rule and 92.80% pass direct geometric and shading support. About 7.23% of proposals are accepted on another primitive and 11.96% on another native parent. These can coexist because crossing a patch boundary does not necessarily change the primitive. The reference-energy-weighted shift of the per-cell sampling centroid is 0.20 mm. Under matched samples, acceptance conditioning changes the response by 0.012 relative RMS and the different reverse interaction adds 0.023. The matched-difference RMS noise estimates are 3.4% and 0.5% on the same reference scale. Comparing the three arms *against the physical bin target* remains unqualified under native lighting, since an extreme contribution is shared across the arms.

| Principal reflector, Tier 1 | Query energy support | R vs bin | DA vs bin | D vs bin | D vs live | D bin signed bias |
|---|---:|---:|---:|---:|---:|---:|
| Native, table precision unqualified | 100% | 0.682 | 0.679 | 0.679 | 0.713 | +8.29% ± 46.80 pp SE |
| Point, precision qualified | 100% | 0.714 | 0.714 | 0.716 | 0.743 | −41.66% |

On the point source, matched acceptance and reverse-hit effects are 0.006 and 0.021 RMS. The fixed-bin residual remains after both interventions. In contrast, other-headlight direct bin RMS was 0.193 native and 0.169 point at qualified precision, so the principal reflector's result is scoped to its measured transport regime.

On 384 held-out native-source states, the direct uniform projection has 97.96% RGB RMS estimator noise, the direct accepted mean has 101.32%, and the reverse accepted mean has 101.29%. The physical bin reference has 7.63%. Native parent `19251`, bin `53`, surveyed cell record `353` accounts for 99.91% of the direct estimator noise variance. It is read by 23 states. The four replica sums on those reads are 0.229, 28.833, 0.443, 0.297. Replaying the 3,072 exact PCG lanes of the outlying cell in the original serial launches reproduced all three RGB coefficients and acceptance diagnostics bit-for-bit. The outlying replica remains in the whole-cohort precision check. [Exact-lane replay](../../evaluation/118G/address_replay.json)

An exact projected layer is present for 301 of 384 independent principal-reflector states. Its median omitted-axis distance is 58.3 mm. 102 lower/upper layer pairs belong to distinct mesh-edge components restricted to the addressed cell. The collision cohort carries 71.16% of native physical bin energy. Its native direct residual share is 72.96% and is descriptive because native direct precision fails. The 301 pairs have an estimated native relative pair contrast of 1.269, with endpoint noise 17.56% and 18.39%. At the noisier endpoint, one pair accounts for 94.81% of endpoint variance. The full cohort misses the frozen 15% gate.

The point-source collision cohort carries 71.97% of physical energy and 79.15% of the direct squared residual. Its relative pair contrast is **1.184**, with endpoint RMS noise **1.62%** and **1.34%**. The point-source cohort therefore has a material, measured ambiguity and the native-source inference remains incomplete. The 79.15% tracks where residual lies and is not an error reduction expected from repairing collisions.

As a descriptive mechanism control, 24 of the 301 pairs have original geometric normals within 1°. Their native relative contrast is 1.161 with endpoint noise 14.77% and 5.91%. This subset still has geometric-depth separation and may differ in shading normal or visibility. Across all primary collision pairs, the first-suffix receiver identity differs in 67.3% of matched draws, including changes between a surface hit and a miss. These results show that the address merges physical states whose responses can differ substantially even at nearly equal geometric normals. They do not isolate a visibility-only causal fraction or qualify a population-level correction.

The qualified live-direction versus fixed-position bin-mean comparisons differ by 0.336 native and 0.346 point-source relative RMS on all 384 positions. That angular quantity is separate from the direct versus reverse projection changes and gives a separate constraint on physical fidelity. It does not establish an optimum or a lower bound for other ECRO representations. [Numerical report](../../evaluation/118G/analysis.json)

## Observation

- The same production parent/bin and both projected coordinates can label layers separated by several centimetres on the BMW27 principal reflector. No such collision was observed in the retained other-headlight, flat-floor or sharp-panel cohorts. The LR3 sofa evaluation had three witnesses.
- Native reverse acceptance changes some hit identities and angular support. Its matched response differences are small beside the historical principal spatial residual. Increased fixed sampling did not resolve absolute native projection precision because one address dominates across-replica variance.
- The previous WL118F principal measurements are recovered by reading the exact historical table and its original 339-query cohort. The direct/reverse remeasurement with expanded address coverage asks a separate question.

## Interpretation

The study establishes a real surface-address ambiguity and a local transport consequence on the qualified near-normal subset. A single projected coefficient cannot preserve both distinct fixed-bin responses of such a pair. The measured normalization and reverse-interaction terms offer little support for a projection-only rescue. The extent to which surface collisions explain the population-level WL118F error is limited by the native sampled estimator and full-pair precision. Collision-associated squared error is descriptive, since spatial variation unrelated to the layer collision can also affect those queries.

## Unresolved Question

The economical surface-aware representation remains unresolved. The full principal-reflector collision contrast and uniform-projection estimates require enough precision to compare matched state budgets. Angular bin averaging remains measurable even for exact surface positions. WL118G does not determine whether a compact surface chart, or an independent change to the angular representation, would meet the existing ECRO physical gate.

## Architecture Verdict

| Required verdict | Outcome |
|---|---|
| 1. Evaluation support and precision | **Support qualified. Native full-cohort precision failed.** All declared A0 strata have 100% geometric support. BMW27 native Tier 1 remains variance-limited. |
| 2. Projection-measure consistency | **Quantified.** Acceptance and intersection identity differ. Their matched RGB effects are small on the principal-reflector witnesses. |
| 3. Surface-address sufficiency | **Localized insufficiency verified.** Same-projection layer collisions exist and a near-normal subset shows distinct transport. Full-cohort response attribution remains precision-limited. |
| 4. WL118F spatial residual cause | **Partially resolved.** Projection differences contribute little in the controlled comparison. Surface collisions are plausible contributors, with population effect unqualified. |
| 5. Matched-budget representation adequacy | **NOT_RUN.** The 4×4×4 alternative was ineligible at the frozen A2 gate. |
| 6. Selected correction validity | **NOT_RUN.** No correction frozen or implemented. |
| 7. Native-bin fidelity | **Qualified negative on the point source.** The tested direct projection retains large fixed-bin residual. The native-source comparison remains precision-unqualified. |
| 8. Live-direction physical fidelity | **Angular difference qualified on sampled positions.** Full-frame candidate qualification NOT_RUN. |
| 9. LR3 and historical capability preservation | **Bounded controls completed.** Historical LR3, near-contact and sharp results stand. New candidate regression NOT_RUN. |
| 10. Geometry-edit and learned-state viability | **NOT_RUN.** No geometry-edit rebuild, source-reuse deployment or new training. |
| 11. Overall candidate eligibility | **STOP_STAGE_A_PRECISION.** A3 and stages B–D ineligible. |

## Reproducibility

The visual review starts with the two authenticated WL118E full camera frames and HIGH crops whose poses match the WL118G −8° and +8° witnesses exactly. The new overlays show physical live and bin-mean responses, reverse probes, direct projection, and signed direct-minus-bin error at the recorded sample pixels. The same display scale applies to each arm within a light. The muted frame underlay serves as scene context. The two marked collision examples use cross-sections of the original reflector mesh at the reconstructed primitive/barycentric positions, with point-source response swatches. Supplementary figures show the LR3 sofa/floor and untextured sharp panel controls. [Visual review](../../evaluation/118G/index.html) · [Figure provenance and selection](../../evaluation/118G/visual_review.json)

- Authenticated 34 WL118E and 17 WL118F review files against their historical Git blobs and the current working tree. Their frozen execution commits are present on this branch. All inherited WL118F conditional dependencies were matched to the committed raw SHA-256 values. [Authentication](../../evaluation/118G/authentication.json)
- Freeze `8a8921c3`, execution `be464eef`, A0 compatibility amendments `86e7c79f` and `85ab42f8`, analysis/contracts `73c9dc07` and execution scheduling `19202ade` / `0fda9e59`. The first A0 invocations failed before transport evidence and were recovered without changing the gate. The native BMW27 serial run was interrupted after saving two replica files, and the detached workers reused both. [A0 execution fixes](../../experiments/ecro_high118g/protocol/amendment_1_execution.md) · [Replica scheduling](../../experiments/ecro_high118g/protocol/amendment_2_execution.md)
- A trial of early interaction evaluation did not match the same-sample numerical tolerance and was excluded. The Tier 1 speedup groups the same PCG substreams without changing their states. On the fixed 256-spp replay it preserved all accepted counts and geometry statistics, with RGB relative L1 at most `1.26e-18`. [Tier 1 execution](../../experiments/ecro_high118g/protocol/amendment_3_execution.md) · [Same-sample check](../../evaluation/118G/grouping.json)
- All GPU activity used LabServer69 RTX 3090 with NVIDIA driver 550.54.15. The inherited stack is Mitsuba 3.8.0/Dr.Jit 1.3.1 for BMW27 and sharp, and Mitsuba 3.6.4/Dr.Jit 1.0.5 for LR3. The extended BMW27 launch took 580 s wall time, and its worker timers sum to 1,167 s for paired tables and 965 s for collision endpoints. The 5 s whole-device monitor peaked at 8,826 MiB across 313 samples. Paths, query IDs, source descriptors, seeds, independent checkpoints and sampled GPU counters accompany the bundle. [Resource and provenance](../../evaluation/118G/resource_and_provenance.json)
- The BMW27 survey took 46.6 s to build and authenticate. It stores 434 float32 RGB rows per source (5,208 B), 3,472 B of ideal packed key metadata and 740,564 B for the diagnostic area sampler. These are sampled-address and construction costs. A full camera-independent layout, applied readout, geometry updates and new generator state were not deployed or timed. [Query-level evidence](../../evaluation/118G/paired_witnesses.npz) · [PDF review](../../evaluation/118G/index.pdf)
- An independent local calculation from the exported replica arrays reproduced all 72 evaluation table-to-reference RMS values to `2e-7` after float32 export. Negative signed squared differences remain in the raw JSON.

The server launcher is `experiments/ecro_high118g/run69.sh`. The local analysis command is below. The reviewer builder accepts the same raw directory and an optional `--pdf-browser` executable for printing the HTML.

```text
python -B experiments/ecro_high118g/analyze118g.py results/ecro_high118g/raw69 --tier 1 --primary-only-extension
```
