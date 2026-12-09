# WL118F — Spatial Transport Adequacy and Allocation

Execution 2026-12-08 KST. Evidence closed 2026-12-09 KST on `ecro_lr3_adapter`.

**Decision.** Stage A2 failed the frozen BMW27 adequacy gate at qualified precision. The tested native-angle, area-sampled spatial hierarchy reduced the principal-reflector error and left a large residual at 8×8. The historical subdivision already covered the principal reflector in the retained query corpus. Empty and low-acceptance children contributed none of that reflector's deficit. A3 and stages B–D are `NOT_RUN` by eligibility. An economical reusable correction within ECRO remains unestablished.

## Implementation Fact

The experiment reuses the qualified WL118E event-2 boundary, native BMW27 and LR3 materials and 64 equal-solid-angle bins. Physical HIGH is camera events 3–96. Each conditional estimate starts at the actual second interaction. Prefix throughput is applied consistently to both conditional estimates and table readout. LOW, ER and geometry coupling, Single/Global ownership, and the learned HIGH objective stay as defined in the existing architecture. The oracle diagnostic is experiment-local. [Frozen protocol](../../experiments/ecro_high118f/protocol/stage_a.json)

The hierarchy uses the longest two axes of the clipped parent AABB. Within each supported native patch/bin, one 8×8 area × solid-angle probe bank supplies all hierarchy levels by pooling RGB sums and accepted counts. Empty cells read the nearest occupied ancestor. Each tier uses four independent tables and four independent conditional replicas per light. `Qexact` retains the actual camera direction. `Qbin` samples the native direction bin at the same physical point, applying geometric and shading support checks. The latter comparison keeps within-bin angular averaging in both arms and can retain discrepancies from the accepted reverse-probe measure.

For each region, up to 24 keys were frozen by development-view prefix frequency before any transport estimate. Evaluation uses a separate uniform sample of up to 96 event-2 hits per region and view, with inverse inclusion weights from the full region. BMW27 uses headlight view 4 with development yaw 0° and ±4°, and independent query seeds at ±8° and ±12°. The ±12° poses are new relative to WL118E. LR3 uses development indices 0, 2, 4 and evaluation indices 1, 3, 5 within its development camera list. The sharp mesh analogue uses a planar GGX α = 0.01 panel and original room and box extents with Lambertian surroundings. It has no WL93E checker texture. The same scene geometry and query IDs were used for the native source and a diagnostic point source. The sharp evaluation uses ±8° yaw. Historical sealed data were excluded.

## Measurement

### A1 — Retained WL118E failure and WL118D aggregation

All 34 entries in the WL118E manifest matched both disk and historical Git bytes at `385bd352`. All ten recorded freeze, execution and closing commits are ancestors of this branch. The WL118E worklog, experiment and evaluation have an empty diff from that checkpoint. The historical event-2 qualification, small hemisphere and probe-identity effects, and 99.47% position share on 18 eligible reflector development pairs are preserved. The historical odd-view pair count remains zero. The historical principal-reflector energy share is 17.7%. The failed gate reported headlight systematic RMS 0.898 → 0.861, signed bias −68.67% → −56.71%, and independent new-view RMS 0.671 → 0.645. LR3 passed oracle non-regression and BMW27 pooled precision was unqualified. [Authentication](../../evaluation/118F/authentication.json) · [WL118E](118E_WORKLOG_HIGH_REPRESENTATION_READOUT_FIDELITY.md)

The A1 accounting pairs the retained six-camera 2×32-spp physical conditional queries with the four WL118E Stage C tables. Percentages in the last two columns are signed RGB energy error relative to the named stratum's physical HIGH. Their sampling differs from the historical independent full-camera reference. The per-query RMS cross-products are included in JSON. The short retained conditional replicates have high RMS sampling error on BMW27 and are used here for descriptive energy accounting.

| Scene and stratum | Queries | Share of reference energy | Stratum energy on selected parents | Native bias | WL118E 2×2 bias |
|---|---:|---:|---:|---:|---:|
| BMW27, selected | 175,791 | 25.71% | 100% | −55.21% | −46.02% |
| BMW27, unselected | 1,344,712 | 74.29% | 0% | +35.69% | +35.69% |
| BMW27, principal reflector | 108,278 | 17.88% | 100% | −72.22% | −61.37% |
| BMW27, other headlight | 174,785 | 42.25% | 6.07% | −1.49% | −2.07% |
| BMW27, historical headlight crop | 37,127 | 9.27% | 96.97% | −68.67% | −56.61% |
| BMW27, floor | 414,738 | 6.66% | 0% | +8.93% | +8.93% |
| LR3, selected | 77,565 | 1.92% | 100% | −17.68% | −8.97% |
| LR3, unselected | 2,515,096 | 98.08% | 0% | −2.38% | −2.38% |
| LR3, sofa and cushions | 402,277 | 15.59% | 11.68% | −11.71% | −10.82% |
| LR3, floor | 230,238 | 5.71% | 0% | −4.58% | −4.58% |

Across all retained BMW27 query energy, selected parents contributed −14.19 → −11.83 percentage points of signed error. Unselected parents contributed +26.51 points in each arm. The principal alone contributed −12.92 → −10.98 points. The region-wise signs explain how partial headlight recovery and an increase in the pooled signed excess can occur together on these prefixes.

Exact first-intersection replay covered all four historical construction streams per scene. Summing all four child counts reproduces every saved selected parent/bin count. BMW27 had 54,052–54,208 empty slots and 22,529–22,839 slots with 1–7 accepts out of 668,928 per replica. Empty child/bins accounted for 0.000142% of selected query/replica reads and 0.00000194% of selected physical RGB energy. The 1–7 class accounted for 0.00403% of selected physical energy. The principal and retained headlight crop touched neither class. On LR3, empty-slot reads accounted for 0.0158% of selected reads and 0.0193% of selected energy. The 1–7 class carried 0.293% of its selected energy. [Retained query and replay measurements](../../evaluation/118F/retained_analysis.json)

One deterministic near-angle pair per retained child/bin yielded 184 principal-reflector witnesses within 2° with 42 mm median separation and relative RMS contrast 1.109. These finite-angle pairs use the short retained references and give descriptive evidence. The A2 fixed-bin control below isolates position more directly. LR3 sofa/cushion pairs yielded 1,205 witnesses with 42 mm median separation and 0.344 contrast on the same definition. The other-headlight retained pair cross-product was negative, so its short-reference result is unresolved.

All 64 retained WL118D BMW27 table/count pairs were available. They contain 50,107 zero-count replica slots and 24,736 slots with 1–7 accepts. None of the zero-count slots contains nonzero radiance. The matched retained WL118E query reads touched neither category in any of the 64 replicas. Accepted-count weighting changed signed readout by +0.00850 percentage points of reference RGB energy, from −13.9651% to −13.9566%. The query-weighted absolute difference was 0.0849% of reference energy. This comparison reuses the saved banks and does not rerun training. [WL118D pair hashes](../../evaluation/118F/retained_d_input_pairs.json)

### A2 — Bounded spatial adequacy

Tier 0 ran 512 conditional spp per state and 8,192 probe spp per key per replica. The frozen extension ran 2,048 and 32,768 respectively because the LR3 independent evaluation had insufficient overlap with development keys. The extension reused the frozen keys and query locations, so it increases precision at those keys while leaving absent-key coverage unresolved.

Relative RMS is the square root of the independent, cross-replica squared error over cross-replica squared reference energy, with both sums using camera contribution and inclusion weights. A score qualifies for a region when reference energy coverage is at least 70%, and reference and predicted estimator RMS errors are each at most 15% of the signal. The signed bias SE is across independent replica pairs. Negative squared estimates are retained in JSON and displayed as zero RMS, so zeros in precision-limited or low-coverage rows carry no adequacy interpretation.

| BMW27 principal, tier 1 | Covered energy | 1×1 RMS | 2×2 RMS | 4×4 RMS | 8×8 RMS | 8×8 bias | Relative RMS reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native source | 79.46% | 0.930 | 0.863 | 0.809 | 0.744 | −32.38% ± 1.12 pp SE | 20.03% |
| Diagnostic point source | 80.29% | 0.937 | 0.880 | 0.838 | 0.755 | −34.77% ± 0.07 pp SE | 19.41% |
| Frozen maxima and improvement target | ≥70% | | | | ≤0.25 | ≤15% absolute | ≥25% |

There are 339 supported states of 384 independently sampled evaluation states. For the native source, the reference and finest table noise estimates are 9.49% and 5.69%. Their point-source counterparts are 1.53% and 2.30%. Tier 0 independently gave 0.933 → 0.758 at 79.05% coverage for the native source. Tier 1 BMW27 native-source 8×8 RMS is 0.572 and 0.852 at −8° and +8°, and 0.736 and 0.786 at the new −12° and +12° poses. The negative-yaw views individually cover 69.5% and 67.4% of their reference energy, and the positive-yaw views cover 86.7% and 92.9%. These scores concern principal-reflector witnesses. The historical full-image, headlight crop and wide-view gate remain the separately authenticated WL118E results.

The exact-position native-bin control gives RMS 0.302 against the live directions on the same covered native-source states (0.315 with the point source). Using this control as the target leaves principal 8×8 RMS of 0.711 and 0.724. Both comparisons qualify for measured precision. Within 39 of the 2×2 child/bins with repeated independent hits, the same-bin conditional responses differ by 0.829 native-source RMS and 0.855 point-source RMS at mean pair separation 38 mm. This compares averages over the same angular integration domain at different positions in one first/last pair per child/bin.

| Independent evaluation control | Native-source covered energy | Native-source 1×1 → 8×8 RMS vs live direction | Scope |
|---|---:|---:|---|
| BMW27 other headlight shapes | 75.65% | 0.622 → 0.281 | Qualified. Held-out source moves 0.557 → 0.233. |
| BMW27 paint | 66.14% | 0.413 → 0.425 | Coverage and native-reference precision limited. |
| BMW27 flat floor | 4.20% | Unqualified | 25 supported states at tier 1. |
| BMW27 distributed tire/diffuser/interior/platform | 37.23% | Unqualified | 51 supported states at tier 1. |
| LR3 sofa/cushion, floor, distributed | 0.59%, 0%, 0.48% | Unresolved | 1, 0, and 1 supported states of 288 per region. |
| GGX sharp-panel analogue | 51.17% | 0.344 → 0.332 | 97 supported states of 192. On those states, RMS vs exact-position bin mean falls 0.0589 → 0.0065. |

The covered sharp-panel states keep a live-angle difference of 0.329 between the exact-position bin mean and live queries. It stays approximately 0.335 with the point source. This identifies angular averaging on this controlled panel and covered angles. It does not qualify the full sharp family or the historical WL93E textured reflection. The LR3 query evidence preserves the historical WL118E LR3 pass and leaves new independent spatial adequacy unresolved. The 24-key/view-frequency rule gave little overlap on LR3, including the flat and sofa/cushion strata motivated by WL114D.

The three comparison images rasterize actual sampled HIGH query RGB values. They share a per-figure display transfer and retain the sampled pixel identities. Full-fidelity curvature-candidate render crops and raw buffers remain accessible through the historical WL118E package. The PDF prints the same reviewer HTML in three A4 pages. [Reviewer index](../../evaluation/118F/index.html) · [Reviewer PDF](../../evaluation/118F/index.pdf) · [Tier 0 metrics](../../evaluation/118F/tier0_analysis.json) · [Tier 1 metrics](../../evaluation/118F/tier1_analysis.json) · [Tier 1 query-level buffers](../../evaluation/118F/witness_buffers.npz)

## Observation

- The WL118E allocation included every observed principal-reflector parent with response on retained queries, and the matched-bank curvature control remains exactly the 2×2 arm there. For the A2 other-headlight region it selected only 0.19% of native-source energy. The broader A1 other-headlight group uses a different mask and found 6.07%. The retained BMW27 and LR3 floors had no selected parents.
- The principal parents had enough child probes for the observed responses. In A2 the 8×8 primary scores also had zero fallback reads on the supported states under both sources. Increasing resolution recovered signed energy monotonically on this sample and left large systematic error in both angular controls.
- Across 21 same-slot principal pairs, mean hit separation is 76 mm, mean normal chord is 0.523 and mean difference in first-suffix same-shape probability is 0.266. The sampled native-source correlations of response contrast with distance, normal chord and the same-shape probability difference are −0.02, +0.04 and +0.07. First-suffix shape return is a combined geometric and directional statistic. It does not independently control visibility.

## Interpretation

On the observed principal reflector, missing allocation and child fallback cannot explain the WL118E shortfall. Spatial averaging within populated 2×2 children is material, including when angular integration is held fixed. Finer uniform AABB subdivision recovers part of the signed loss. The remaining discrepancy against the bin-mean physical control demonstrates a substantial unresolved spatial/probe-measure error for the tested layout. Comparing live directions to the exact-position native-bin mean additionally exposes a within-bin effect on the new witnesses. This effect is compatible with the historical 99.47% position result because its estimand and witness set differ.

Curvature misses several surfaces that carry response, including planar floor. The data establish that allocation outside the principal reflector is uneven but do not establish a replacement criterion. The near-angle and same-shape measurements do not distinguish changes in local normal, disconnected surface pieces within a patch, neighboring geometry and secondary visibility. Separating these effects requires geometry- and visibility-controlled evidence. Importance under the probe measure also remains a possible contributor to the finest table's error after occupancy and sampling variance are accounted for.

## Unresolved Question

Whether another camera- and source-independent spatial parameterisation of the same native-bin response can preserve the needed BMW27 structure at an economical state cost remains open. The present result bounds the tested AABB hierarchy on the qualified witnesses. It does not supply a representation-class lower bound or select a new correction. The uncovered BMW27 and LR3 energy, visibility–normal attribution, LR3 near-contact transfer, and learned/dynamic viability remain separate open measurements. The error-informed allocation control was ineligible after A2, so the measured improvement cannot be used as a matched-budget comparison.

## Architecture Verdict

| Requested verdict | Result |
|---|---|
| 1. WL118E failure attribution | **Partially resolved.** Principal coverage and fallback are ruled out on retained reads. Within-child spatial variation is qualified on new witnesses. The relative contributions of parameterisation, probe measure, local geometry and visibility are unresolved. |
| 2. Spatial representation adequacy | **Failed for the frozen hierarchy.** BMW27 principal 8×8 fails RMS, bias and relative improvement gates at qualified precision. |
| 3. Child precision and fallback | **Not a dominant principal-reflector cause on measured reads.** Counts replay exactly, the principal never uses the empty/low classes, and the tier-1 comparison qualifies. Empty and low cells elsewhere remain recorded. |
| 4. Allocation efficiency | **A3 NOT_RUN.** WL118E coverage is quantified. A matched-state-cost error-informed alternative was ineligible. |
| 5. Geometry-conditioned correction validity | **NOT_RUN.** No candidate freezes or layout replacements. |
| 6. BMW27 physical fidelity | **A2 principal witness gate failed.** No new C full-frame physical candidate qualification. WL118E's static failure stands. |
| 7. LR3 and historical capability preservation | **New qualification unresolved.** LR3 candidate and near-contact regressions are NOT_RUN, and the sharp analogue is descriptive on its covered states. WL118E's LR3 oracle pass and historical worklogs remain preserved. |
| 8. Source-independent layout validity | **Not demonstrated.** The fixed diagnostic layout shows the principal deficit with both sources. Geometry-conditioned candidate validation is NOT_RUN. |
| 9. Rigid-edit and reuse contracts | **NOT_RUN.** No edited-geometry layout correspondence, stationary receiver or reuse test became eligible. |
| 10. Focused learnability | **NOT_RUN.** No candidate subspace fit, training, checkpoint or learned HIGH render. |
| 11. Overall candidate eligibility | **STOP_STAGE_A2.** A3, B, C and D ineligible. No architecture adoption. |

## Reproducibility

- Frozen protocol `6cf0145d`, diagnostic tracer and resumable launch `2f074e74`, sharp execution-only amendment `942fd14a`, offline analysis and contracts `9437be28`. The initial sharp process failed before evidence because the native adapter requires triangle meshes. The same rectangles, orientation and materials were supplied as two triangles per rectangle. The original BMW27/LR3 tier-0 data and failed launcher status were retained. The sharp replay produced its eight missing tier-0 files with the original seeds, and the bounded tier-1 run completed all three scenes. [Amendment](../../experiments/ecro_high118f/protocol/amendment_1_execution.md)
- LabServer69 RTX 3090 24 GiB, NVIDIA driver 550.54.15. BMW27 and sharp used Mitsuba 3.8.0 / Dr.Jit 1.3.1. LR3 used Mitsuba 3.6.4 / Dr.Jit 1.0.5. The provenance JSON records scene and camera hashes, query populations, launch IDs, raw-checkpoint hashes and artifact paths. The seed formula identifies scene, tier, source, replica and sampling domain. Detached launches resume from completed replica files. [Resource and provenance](../../evaluation/118F/resource_and_provenance.json)
- The shared GPU monitor recorded 205 samples at 5 s spacing during the two launch windows and a peak of 5,143 MiB used. It samples the whole device. The detached sharp tier-0 replay ran between windows. The tier-1 launch lasted 765 s, with BMW27's eight banks totaling 294.7 s of construction and 424.9 s of conditional sampling by worker timers. LR3 totaled 20.0 s and 29.0 s. The sharp control totaled 7.5 s and 8.2 s. The WL118E selected-count replay totaled approximately 13.0 s on BMW27 and 3.3 s on LR3. These timings describe diagnostic execution on 69.
- The BMW27 hierarchy stores 110 surveyed native keys for 77 parents. The float32 RGB payload is 84,480 B for 8×8 alone and 112,200 B for all four dense levels. A sorted int64 key map is 880 B, per-parent axes and bounds add 1,848 B, and byte-valued support at all levels would add 9,350 B. The LR3 and sharp costs are in the metrics. This is sparse-key accounting, distinct from the WL118E full angular layout, which added 8,027,136 B of RGB plus 418,220 B of lookup on BMW27. The experiment gives no matched allocation cost, learned generator size, edited-state build time or deployed readout time.
- Replay verifies known spatial addresses, count and RGB-sum conservation, and nearest supported ancestor fallback. On the sharp mesh the inherited independent full trace and event-2 restart have identical event buckets with matched random streams. Two point sources superpose to relative L1 `4.99e-9` using the same probes. Zero source yields zero output and accepted counts are source-independent. The fixture exercises the diagnostic interface. [Contract tests](../../evaluation/118F/contract.json) · [Artifact hashes](../../evaluation/118F/manifest.json)
- Independent local verification recomputed the BMW27 principal RMS and bias at all four levels and both sources from exported query RGB replicas and explicit pair products. Scores agree within `1e-7` after float32 export. The package index, image encodings, and all 63 retained raw checkpoint hashes also verified. [Machine-readable decision](../../evaluation/118F/decision.json)
