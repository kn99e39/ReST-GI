# Worklog — HIGH Representation and Readout Fidelity (WL118E, 2026-12-08)

This suffix batch follows WL118B, WL118C and WL118D. It asks why the native BMW27 oracle loses concentrated HIGH transport, and whether one bounded spatial correction can recover it under the existing ECRO contract. The specified Claude session `f38ceacd-5290-4c4f-b87e-a4ba10658173` contains the WL118C/D execution and close-outs. Its prior verdicts are preserved, including the WL118D A3x outcome and Stage B stop. The current owner brief authorises WL118E.

**Outcome.** The event-2 boundary passed on both scenes. Crossed-state measurements identified position averaging as the dominant error mechanism on sampled BMW27 reflector slots. The spatial subdivision reduced the headlight deficit from 68.7% to 56.7% and passed LR3 non-regression. It failed the frozen BMW27 static gate. Stage C ended at `STOP_STATIC_GATE`, leaving the rigid-edit, controlled sharp fixture and learning stages ineligible. The candidate has no production disposition.

## Implementation Fact

The native output slot represents suffix radiance in RGB for one mesh patch and one of 64 outgoing bins in its area-weighted patch frame. A patch is grouped by shape, dominant geometric face-normal class, 25 cm world cell and supported side. Native construction samples clipped triangles by area and outgoing directions uniformly in `dz dφ`, an equal-solid-angle measure. It starts a reverse ray 2 mm from each sampled point and accepts a mapped hit within 1 mm of that point. It estimates the accepted-sample mean of probe events 2–95. Camera events 3–96 are the corresponding suffix. At event 2, the world-space reverse ray direction points back towards event 1. The runtime computes the slot once from the actual hit, applies a clamped angular index and reads one constant RGB value.

```text
LOW = NEE(event 1) + w1 * NEE(event 2)
HIGH_native = w1 * B[patch(p2), bin(ω2→1)]
HIGH_continuous = w1 * E[sum of NEE contributions at camera events 3–96 | p2, ω2→1, BSDF2]
```

The first-vertex weight `w1` is the native BSDF sample weight, including its cosine and PDF convention. The suffix samples the live event-2 BSDF and carries its own weight. Native area-light NEE evaluates the BSDF with its cosine and multiplies by the emitter-direction sample weight, which incorporates the emitter PDF and visibility. Table readout applies `w1` once. The event-2 NEE term is explicit and excluded from the suffix. The native reference uses NEE and BSDF continuation without emitter-hit terms or roulette. These evidence claims cover the inherited estimator and its native glass visibility and sampling rules.

Stage A code lives in [experiments/ecro_high118e](../../experiments/ecro_high118e/). It retains the original event-2 interaction for the continuous-query estimator, with a separate RNG stream for the independent control. It reproduces the existing renderer with the same random stream in the paired identity test. Capacity fits use one nonnegative RGB coefficient per occupied key and per source. The exact minimizer is the per-channel, squared-throughput-weighted mean. The tests separate independent holdout states from development states, with native fallback and coverage reported for unseen keys. Spatial and angular children in the Stage A fit are diagnostic controls.

## Measurement

### Retained evidence and boundary qualification

All 94 artifacts listed in the WL118B/C/D manifests match their hashes. The retained experiment directories match the WL118D close-out tree. The Stage A freeze and execution/render amendments are ancestors of that tree. WL118D's raw summary matches its reviewer copy. Independent recomputation from the retained raw mean maps gives HIGH L1 **0.652**. Its precision-ladder value is 0.65155. Independent recomputation of the eight group differences gives **−17.10% ± 2.49% SE**, with historical 16×16 systematic relative RMSE **0.624**. The retained native O512 float32 field hash equals the WL118D metadata. Fresh O512 renderer replay agrees with the native adapter to **1.09e−7 relative L1** or better across the six views.

| Case, 160×90 | Camera spp per replica | Continuous HIGH bias, 95% interval | Continuous HIGH systematic RMSE | Native HIGH systematic RMSE | LOW systematic RMSE | Boundary |
|---|---:|---:|---:|---:|---:|---|
| BMW27 pilot | 128 × 4 | −10.18% [−28.29%, +7.94%] | 0, noise-corrected estimate clipped | 0.705 | 0.137 | Precision inadequate |
| BMW27 disjoint extension | 512 × 4 | −2.50% [−4.62%, −0.39%] | 0.029 | 0.714 | 0, noise-corrected estimate clipped | Pass |
| LR3 | 128 × 4 | +0.01% [−0.29%, +0.32%] | 0, noise-corrected estimate clipped | 0.046 | 0, noise-corrected estimate clipped | Pass |

The table uses 4×4 blocks at 160×90, which match the area of the historical 16×16 blocks at 640×360. The BMW27 O512 field is fixed across the fresh readout replicas. Its current uncertainty is conditional on that table. The four LR3 oracle tables are independent, with 512 construction spp each. The split implementation is exact for each of the seven event buckets in the paired BMW27 and LR3 identity traces.

BMW27's matched-prefix native versus continuous comparison gives **0.717 systematic relative RMSE** and **−9.47% ± 0.30% SE** HIGH bias. Independent-camera native versus reference bias is **−11.74% ± 0.62% SE** in the 512-spp extension. The headlight crop is **−70.82% ± 0.48% SE**, with 0.907 systematic RMSE. Continuous readout in that crop is **+0.28% ± 0.65% SE**, with 0.024 systematic RMSE. The corresponding native wheel, underbody, paint and floor crop biases are −31.8%, −30.0%, +12.7% and −13.6% in this focused regime. Some local continuous and native comparisons retain substantial sampling uncertainty, especially the wheel and paint. HIGH is reported separately from GI and TOTAL in the image package.

### Projection, coverage and crossed states

Native readout clamps negative patch-frame elevation to its first ring, though native target projection samples only positive elevation. These queries make up 1.10% of BMW27 event-2 hits and 1.35% of its measured continuous HIGH energy. Native reverse probes can accept a hit assigned to another patch. Changing the reverse offset from 2 mm to 0.1 mm raised the query-frequency-weighted same-patch acceptance from 96.40% to 96.88% on BMW27 and changed the projected energy of the independent holdout states by −0.22%, with 1.28% relative L1 between the paired tables. These are fixed-sample, 32-spp construction controls. Their measured size is too small to account for the dominant BMW27 discrepancy.

The exact native-layout conditional fit has empirical development systematic relative RMS 0.612 on BMW27. With position-only, direction-only and joint subdivisions this becomes 0.502, 0.538 and 0.467. Native-layout fitted keys cover 9.1% of independent holdout HIGH energy. The joint controls share support on 1.7%. The independent conditional target noise term is 10.64 times its cross-product reference squared estimate on the whole holdout. Those limitations preclude population-capacity and transferable-reconstruction conclusions from the fits. LR3 has 94.4% native-fit holdout energy coverage and improves from 0.143 to 0.096 systematic relative RMS. The comparison supports a construction/query-distribution component on those LR3 states.

The crossed-state diagnostic evaluates `L(pA,dA), L(pA,dB), L(pB,dA), L(pB,dB)` at two authentic event-2 positions in one native slot. Each alternative holds the other variable fixed and preserves the native BSDF, angular support and scene. Two 4,096-spp conditional replicas provide unbiased cross-products for the squared contrasts. On the BMW27 chrome reflector, **18 valid development slot pairs** assign **99.47%** of the measured contrast to position, **0.30%** to direction and **0.23%** to interaction. The estimated contrast-noise fraction is **0.69%**. The odd-view subset has zero eligible reflector pairs. The crossed-state BMW27 paint and floor controls are precision-limited. LR3 floor position accounts for 99.5% of contrast across 48 valid slots in each of two camera groups. No camera or fitted radiance determines candidate allocation.

### Physical path contribution

In the BMW27 512-spp continuous estimates, headlight components carry **60.5% ± 0.2% SE** of the RGB sum by event-2 shape. The first chrome reflector contributes 17.7% of physical HIGH and is 66.3% low in native readout on matched prefixes. That shape accounts for **−11.71 percentage points ± 0.08 points SE** of the total HIGH bias before cancellations. The other chrome interior carries 22.9% of physical HIGH and is 2.3% high. The different behaviour within this material family distinguishes the affected physical paths from the material label. Paint and floor carry 22.5% and 7.0% of HIGH by event-2 shape. Native glossy first-event branches at the floor and principal paint account for 7.1% and 3.7% of total continuous HIGH, respectively. The authenticated floor is GGX rough plastic with alpha **0.0999824**. The glossy shell is Beckmann rough plastic with alpha **0.01**. The near-delta floor wording in WL118D's open question differs from the exported parameters. The historical record is retained.

## Observation

The dominant measured gap is downstream of the event-2 boundary. Within the same reflector slot, the conditional response changes substantially with position. For these crossed states, the angular contrast is small. In the six-view workload, the position-sensitive reflector contributes a larger signed deficit than the net HIGH bias because other shapes provide partial cancellation. Curved patch normals on the qualified reflector witness slots have mean cosines in the range 0.888–0.906.

## Interpretation

The native table averages physically different responses to a single value in the sampled reflector cells. The same-prefix decomposition and crossed-state intervention identify within-patch spatial loss as a binding mechanism in this concentrated region. They do not establish how much stems from normal variation versus secondary visibility, or whether the full scene is limited by this mechanism alone. Native reverse-probe handling and the horizon clamp are measured contributors of smaller scope. The native oracle serves as a construction/readout baseline, with the empirical fit a distinct diagnostic.

## Bounded correction

The candidate splits geometry-selected curved parent patches in two axes while preserving their native angular chart. Eligible parents have area-weighted cosine ≤0.93. They are ranked by geometry and capped at one eighth of the layout. Each selected parent has four piecewise-constant child responses, constructed by grouping the same native probe samples as the matched parent oracle. The parent remains available for unsupported child bins and keeps its inherited relation role. This adds at most 50% to the RGB table payload plus axis/midplane/child lookups. The experiment changes the outgoing spatial projection. Materials, path sampling, source and geometry coupling semantics remain those of the native workload.

The candidate and physical gate were frozen at `4b8bac92` before candidate evidence. The server preflight needed two execution fixes. Commit `67afd637` corrected the sensor-free synthetic test invocation. Commit `af9e4c8c` expresses the same child quadrant with an integer selection supported by the older LR3 Dr.Jit version. Both native replay smokes passed. The serial BMW27 worker held about 2.1 GiB of a 24 GiB GPU and was using one host core. Commit `4e5e9d0d` resumed from the completed table and frame files and assigned independent replicas to four workers on the same server. These were scheduling and compatibility changes under the frozen protocol. The six inherited BMW27 and six LR3 development views are paired with independent physical estimates. Two new fixed BMW27 headlight views supplement the historical views. The primary static gate precedes the rigid edit, the sharp-interreflection control and learnability. [Candidate and physical gate](../../experiments/ecro_high118e/protocol/stage_bc_spatial.json)

## Static qualification on LabServer69

Each scene has four independent 512-spp table replicas, 512 camera spp per view per replica and separate physical reference streams. The candidate and native tables pool the same accepted probe samples and share the camera prefixes. The smoke control reproduces the existing native builder with relative L1 of `7.69e−9` on BMW27 and `2.93e−8` on LR3, with identical accepted counts. The source-superposition, zero-source and event-partition tests passed. LOW is shared bitwise by design for the paired arms. Against the independent reference, absolute LOW bias was 0.86% for BMW27 and 0.019% for LR3, with noise-corrected systematic RMSE clipped to zero.

| HIGH case | Native relative L1 | Candidate relative L1 | Native systematic RMSE | Candidate systematic RMSE | Native energy bias | Candidate energy bias |
|---|---:|---:|---:|---:|---:|---:|
| BMW27 pooled, eight views | 0.887 | 0.862 | 0.642 | 0.618 | −7.13% | −4.48% |
| BMW27 headlight crop, view 4 | 0.761 | 0.702 | 0.898 | 0.861 | −68.67% | −56.71% |
| BMW27 two new views | 0.806 | 0.774 | 0.671 | 0.645 | −26.08% | −23.11% |
| LR3 pooled, six views | 0.0532 | 0.0522 | 0.0467 | 0.0443 | −2.70% | −2.53% |

The BMW27 pooled native noise share was 60.76%, exceeding the 25% ceiling. Pooled errors are descriptive at this precision. The headlight crop and new pooled views have native noise shares of 1.21% and 12.24%, respectively. Their systematic RMSE reductions were 4.16% and 3.78%, short of the respective required 25% and 20%. Their candidate biases also exceeded the absolute margins of 15% and 10%. These regions independently fail even with the full-image precision limitation. LR3 clears both non-regression requirements. Its paired candidate-minus-native energy drift is +0.174%.

The candidate selected 2,613 BMW27 parents, including 56 on the principal chrome reflector. It added 8,027,136 RGB bytes and 418,220 lookup bytes. LR3 selected 402 parents, adding 1,234,944 RGB bytes and 161,020 lookup bytes. The unchanged curvature rule selected zero floor patches on both workloads. The test therefore establishes the outcome for geometry-selected subdivision of curved patches. The LR3 floor diagnostic independently showed position variation within flat patches.

The server reached `STOP_STATIC_GATE` at 22:13:05 KST. The final parallel launch took 12 min 27 s. BMW27 table replicas took 107.6–162.6 s and LR3 table replicas took 23.0–32.7 s, with a mixture of serial and shared-GPU timings. The five-second device samples peaked at 7,939 MiB allocated and 100% utilization. Those measurements cover the oracle experiment and do not estimate deployed frame speed.

An independent local replay with cross-replica dot products matched every reported pooled, per-view and regional score from the 56 camera frame files. Local recomputation of the mean arrays was bitwise equal to the server package. The static result narrows the failure to a partial correction on this scene and budget. It does not establish a population capacity bound or resolve which additional geometric information would recover the remaining reflector response. [Frozen static result](../../evaluation/118E/stage_c_static_gate.json) · [Resource and replay evidence](../../evaluation/118E/stage_c_server_evidence.json)

## Reproducibility

- Worktree baseline `7a352139`. Stage A protocol `1a990092`, development-view eligibility and tracer `98e86e12`, 512-spp extension `05927b1b`, crossed-state protocol `b5f8f454`.
- The brief and Claude handoff guided preservation of WL118D's negative learnability evidence, detached execution, GPU checks and the reviewer package. The initial bounded diagnostic was executed on the local RTX 5080 before the owner supplied the current placement instruction. It used Mitsuba 3.9.1 / Dr.Jit 1.5.0 for BMW27 and Mitsuba 3.6.4 / Dr.Jit 1.0.5 for LR3. All local GPU jobs for WL118E ended before LabServer69 execution. Stage C uses the inherited BMW27 Mitsuba 3.8.0 server stack and LR3 Mitsuba 3.6.4.
- Raw local replicas, table audits and conditional query identities are under `results/ecro_high118e/`. The server candidate chain uses `~/rest_high118e/stageC`, with frozen and execution commit markers one directory above. Authenticated source, cameras, layout and asset hashes are in the evidence package.
- The native table holds 20,911 × 64 × 3 float32 values on BMW27 (16,059,648 bytes) and 8,051 × 64 × 3 on LR3 (6,183,168 bytes). Stage A measures diagnostic wall times and shared device sampling. It does not measure an end-to-end runtime or the cost of a learned model.
- Reviewer outputs include untonemapped mean radiance buffers, raw-render comparisons for HIGH, GI and TOTAL, the WL118D crop locations, a shared absolute error scale, independent result summaries, the HTML and its verified PDF. [Reviewer package](../../evaluation/118E/index.html)
