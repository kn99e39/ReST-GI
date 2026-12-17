# WL135B — GPU-resident continuation and frame composition

## Scope and source attribution

The retained execution is WL135A S at `0666fed1`. The existing C2 checkpoint, smooth event schedule and learned response, stochastic rough path, current geometry and receiver maps, and the four independent estimators define the comparisons. The scheduler and native room algorithm retain their current implementation. WL132 designs and training artifacts are read-only inputs.

The standalone reader runs native split, room-first FIX/BOUNCE with OPT1 and OPT2, and the domain-first excursion with exterior continuation. The exterior ray's Torch first-hit determines emitter and optical receiver contributions. Its OptiX ray starts from the historical FP32 0.1 mm offset and supplies native non-emissive pt86 radiance plus its first-hit class. The frame uses the native-room total, the two room optical contributions, direct emitter, and all 16 camera tags. It returns per-order native room, both split receiver maps and the same family-resolved camera array. Coverage, path length, room fraction and truncation are validation fields. The room-first helper also produces classification and point maps that the standalone frame discards. Native split's separately addressed object bucket remains exercised and materialized in both arms.

For B_SPH uniform 1 spp the new S complete-frame profile locates about 74 ms of exclusive host span in NumPy composition and about 11.5 ms in camera array export. The camera export range is 119,537,688 bytes, including 100,663,296 bytes for the FP64 tagged record. The sampled profile of the native exterior walk identifies the original OptiX intersection calls, BSDF and visibility calls, per-step backend evaluation and active checks. The visibility, backend evaluation, intersection and BSDF scopes have roughly 37, 29, 25 and 21 ms of exclusive host span in that complete-frame trace. These spans contain backend dispatch and dependencies. Their values do not equal physical device computation times. Native room and room-first are remeasured separately as well as being retained in the complete-frame capture. These times are distinct from uninstrumented speedup evidence.

## Intended output boundaries

Full validation materializes all the original standalone fields with the same precision. The matched F-full control also performs the original room-first auxiliary readback even though the frame discards it. The resident contract exposes all of the same named component arrays, including native E1/E2/3+ data, receiver contributions, emitting paths and every camera tag, at a synchronized CUDA readiness boundary. The S counterpart runs its original host composition and then makes its full returned arrays resident. A second timing boundary measures explicit host materialization of an already complete device frame. The retained camera comparison uses the full camera record. No RGB-only compare enters the experiment.

WL132 reports its own `components`, event labels, and `frame_xri` in E1/E2/HIGH order. It adds direct emitters outside the reconstructor. This is a separate ownership contract from the standalone fixture reader. Its optical `_walk` exports per-vertex state for functional receiver decisions and cannot use the standalone radiance-only exterior result. Where qualified, a GPU record adapter can retain its original per-event reduction order and component precision. The trained D01 H2 D3 checkpoint is available locally. Its original arm remains the basis for a bounded portability comparison.

## Candidate selection

F preserves camera and room-first arrays as Torch tensors until the downstream consumer or validation request. The native split remains on the original backend and uses a single promotion of the returned FP64 component array to the Torch device. F reuses the authoritative native host array in validation. All compositions preserve the existing order of term groups.

The exterior probe tests a scoped Dr.Jit recorded walk with the same current exit rays, shape object, BSDF, NEE, PCG seed and depth. The original Dr.Jit version lacks `__dlpack_device__`. The earlier legacy export process failed, so the probe retains owned staging buffers and the original FP32 OptiX payload. The global native-film LoopRecord setting stays off. The recorded experiment performs only per-lane radiance and class state updates, with no scatter into film. Any fidelity or economics limitation will be assessed separately from F.

## Standalone timing and output preservation

The matched protocol and implementation froze at `c7e714fe`. Each measured boundary uses four warm synchronized repetitions with arm order rotated, with the original unrelated ray streams and samples held fixed. Values below are median [min–max] in milliseconds. The full camera record is used for the optical-only comparison. F acts downstream and therefore has no independent optical-camera row. Historical budgets are native / OPT1 / OPT2 / domain-first 64 / 16 / 256 / 32.

| B_SPH budget | Boundary | S | F | E | FE |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform 1 | Camera | 138.0 [132.3–143.5] | — | 43.7 [41.7–48.7] | — |
| Uniform 1 | Full | 402.7 [394.7–409.4] | 311.7 [303.2–336.7] | 298.5 [296.3–324.5] | 211.5 [207.6–238.3] |
| Uniform 1 | Resident | 416.0 [402.1–425.5] | 321.2 [319.6–328.1] | — | 223.7 [219.1–229.1] |
| Uniform 4 | Camera | 191.4 [183.9–198.2] | — | 76.4 [71.1–81.6] | — |
| Uniform 4 | Full | 399.6 [393.6–404.6] | 330.7 [322.6–341.3] | 304.8 [303.1–318.4] | 232.1 [230.1–242.1] |
| Uniform 4 | Resident | 422.9 [417.0–472.6] | 337.8 [330.6–381.5] | — | 239.9 [232.1–270.1] |
| Historical mix | Camera | 618.5 [605.8–728.4] | — | 411.2 [400.1–443.2] | — |
| Historical mix | Full | 2,683.6 [2,635.9–2,688.8] | 2,593.2 [2,563.4–2,683.7] | 2,438.4 [2,428.2–2,466.7] | 2,370.6 [2,343.6–2,454.3] |

At uniform 1 spp, full-output F saves 91.0 ms, E saves 104.2 ms and FE saves 191.2 ms, or 47.5%. The independently measured combined frame is 1.90× faster. At historical mixed spp, FE saves 313.0 ms with the same full outputs. The two changes are separately useful and compose in the tested renderer. Differences between the full and resident rows include separately timed native renderer samples, so their difference is not used as a readback estimate. An explicit validation request after the F-resident boundary has a median cost of 8.3 ms at uniform 1 and 8.5 ms at uniform 4. For FE these costs are 8.1 and 9.4 ms. This request includes the original room-first auxiliary readbacks and the retained native host snapshot.

On the 93,672 authenticated uniform-1 exits, projection into the same OptiX ray input and complete pt86 walk from the owned staged arrays takes 133.5 ms with S and 6.1 ms with E. On 374,784 uniform-4 exits it takes 151.0 and 11.3 ms. Both isolated comparisons preserve the first-hit class and native radiance bitwise. They include ray construction and the Dr.Jit return to NumPy, start after Torch has produced the owned FP32 exit payload, and exclude the independent Torch receiver evaluation. Per-lane PCG state and termination remain local to Dr.Jit during E. The scoped flag returns to the original setting before any native film work. E keeps the original exit ordering and consumed lane count at the renderer entry point.

For the uniform-1 full validation frame, Torch peak allocated memory rises from 337.1 to 377.7 MB. Peak full-frame allocation at historical sampling rises from 2,686.9 to 2,725.6 MB. These figures include the retained producer output, the transferred native radiance and F's downstream arrays. They exclude separate Dr.Jit allocations. Fresh binding is 316.5 ms and the first full FE frame is 747.0 ms with disk caches intact. The 119.54 MB camera export is still available and exercised when requested. Its transfer cost is separate from the much larger old host composition span.

| Held case | S full median ms | FE full median ms |
| --- | ---: | ---: |
| Prism, historical | 3,704.3 | 3,265.9 |
| Absorptive sphere, uniform 4 | 427.5 | 251.7 |
| Moved sphere V1, uniform 4 | 429.1 | 253.4 |
| Moved sphere V0, historical | 2,687.3 | 2,449.5 |
| Rough sphere, uniform 4 | 1,452.1 | 1,271.5 |

All tested same-input frames and cameras pass the retained replay envelope. Complete-image differences stay at the FP64 accumulation scale. On the primary 32-camera-spp sphere the paired FE relative L1 is 9.62e-17 for optical HIGH and 2.54e-18 for RAW. The tested rough scene uses the original stochastic internal excursion and the same E and F consumers. Its measured benefit applies to exterior continuation and composition. Small probes cover empty, single and variable-size exit records, current optical receiver outputs, exact first-hit classifications and radiance, and a retained device frame read after another pose has been rendered. No sampled ray family is dropped by promoting the device frame.

Consecutive resident poses at uniform 4 spp reduce host-complete frame median from 455.7 to 294.0 ms and pass pose-revisit checks. E2_MOV uses its own current archived map, loaded separately in 161.7 ms, with a 46.4 ms state bind and one first post-bind frame of 606.2 ms for S or 413.2 ms for FE. These are readout and state-bind measurements. Forward recomputation remains a distinct measured lifecycle from WL134C.

## Recorded runtime interpretation

The separate uniform-1 camera capture changes from 2,525 to 1,998 kernels and 195 to 77 CUDA synchronize calls with E. Camera D→H volume stays at approximately 123.9 MB. Some full-frame synchronization counts rise between captures even while elapsed time falls, because the unchanged native runtime still dispatches its own work. In the source-correlated FE full capture, the compiled OptiX evaluation range records about 0.66 ms kernel time, while owned ray input/output conversion and the original Torch receiver path remain. Compared with the old staged loop, the dominant observed gain comes from removing host progression and repeated dispatch between exterior vertices. The recorded result still performs actual intersections, BSDF work and visibility. Kernel time includes those operations and does not establish their intrinsic minimum. Nsight's monitor lists a Python compute context during each profile whose identity could not be linked to the reported renderer PID. The matched uninstrumented runs are a separate contention-gated tier.

| Uniform-1 complete capture scope | D→H MB | H→D MB | GPU busy ms | GPU idle ms |
| --- | ---: | ---: | ---: | ---: |
| S full validation | 180.5 | 5.4 | 24.8 | 365.4 |
| FE full validation | 193.1 | 30.5 | 24.9 | 216.5 |
| S CUDA readiness | 180.5 | 187.8 | 33.3 | 399.0 |
| FE CUDA readiness | 21.1 | 30.5 | 17.9 | 223.3 |

F's full validation copies the 12.58 MB of HIGH and RAW now composed on CUDA. The original CPU frame already had those arrays on the host. Both full-output variants still materialize the original family record. The native room component upload in F adds 25.17 MB H→D for its existing four FP64 components. F-resident retains the whole family record without D→H and uses no RGB-only policy. S-resident explicitly uploads the full equivalent arrays after its original host composition. Host materialization latency on request is measured separately from ready-to-ready speedup. In the full FE annotated trace, `native_upload` covers the copy plus composition, about 2.65 ms of exclusive host span and 0.19 ms of correlated kernel time. The full materialization span is about 8.61 ms. These ranges overlap other runtime events where applicable. The independent native room renderer costs around 133.8 ms at uniform 1 and 703.4 ms at the historical settings. Independent room-first medians are 15.9 ms and 1,199.9 ms, respectively. These independent intervals are not summed into an exact critical path.

The fresh-process exterior JIT check on the same 93,672 exits measures 7.93 ms for the first recorded result with the existing disk cache and 5.35 ms warm median. The OptiX history records a disk-cache hit and 0.37 ms code generation, 0.00 ms backend compilation and 0.70 ms execution in that captured kernel's backend counters. Those figures are a cached observation. Uncached backend compilation is unmeasured. The retained scheduler and replay module load/compile snapshots are 102.3 and 19.8 ms in that process. Timing boundaries preserve the old per-frame explicit completion guarantees, and the output owner keeps CUDA buffers until the consumer no longer needs the record.

## Historical fidelity and actual trained WL132 portability

The original S128 and L132 comparisons preserve both image halves bitwise under S and the routed candidate at 64 spp per half, with the original independent seed and ROI. S128 remains **NOT_EVALUABLE** and L132 remains **ADEQUATE**. These paths use original room-first and direct lens-first receiver consumption. Their record does not invoke the new pt86 exterior continuation. Qualification of E comes from identical current exit-record probes and the full 32-camera-spp B_SPH, prism and moved-sphere readouts. The original reference definitions remain unchanged.

The actual integrated **trained D01 SPH D3** comparison uses `d01_h2_s13211`, not the physical-carrier smoke from the earlier batches. The file SHA-256 is `9f3e127731594e22171addf88e98890f0c913a3e0c08bd953e872695605d1b35` and the loaded parameter hash `b78dfa508a20d5df17982dce2fc4c570b4d64dbbf11d601bd25cf2be6e760c6c` matches its manifest and remains unchanged. It uses the actual named D3 arm, 128 × 128, its Stage D seed formula, original event maps and an amortized shared build at 65,536 forward atoms. Model load costs 30.7 ms, backend binding 126.0 ms, H2 state build 2,093.6 ms and the shared optical build 2,569.7 ms. Timed renders consume the same resident carrier state. The reduced experimental atom budget and 1/4 spp render schedule are bounded execution comparisons. They do not change the published WL132 physical verdict.

| Integrated D3 boundary | Original host ms | S host ms | SF host ms |
| --- | ---: | ---: | ---: |
| 1 spp | 534.5 | 221.0 | 223.1 |
| 4 spp | 569.7 | 246.6 | 239.7 |

All 205 named components and the full XRI array match bitwise in both budgets. Event mapping, provenance and camera exit histograms agree. The timed rendering attaches the earlier internal S scheduler and an F record adapter to the trained pipeline. The main D3 gain is from the internal scheduling already developed in WL135/WL135A. The final record change did not consistently reduce total elapsed time at this resolution. SF's 4-spp stage snapshot has about 58 ms of original camera walk, 5.8 ms of compiled optical excursion, 143 ms of original functional continuation and 16 ms of final record work. The original path has about 58, 320, 146 and 21 ms respectively in its own snapshot. The remaining D3 continuation has a per-vertex host consumer for functional deposition and event routing. Standalone E returns per-exit radiance and does not attach to that consumer. No trained BMW27 run is reported. The prior WL132 central and corrected results remain intact.

## Architecture verdict — PARTIALLY SUPPORTED

The measured standalone controls support both scoped exterior loop recording and device-resident composition. They preserve the original optics, including rough exterior compatibility, and improve matched full and resident output economics. The lowest host-complete median is 211.5 ms, around 10.6 times the 20 ms budget. Native room is a major residual at uniform low spp. Historical mixed budgets also retain substantial room-first work, actual traversal, learned response computation and the original staging boundary. The measured results identify removable host work and support retaining the new mechanisms as experimental options. They do not bound the intrinsic cost of the unchanged representation or establish a production GPU-only runtime. WL132's functional continuation, modern interop, further native renderer work and any full trained BMW27 performance remain separate decisions.

## Reproduction and review

Baseline `0666fed1`; frozen standalone comparison `c7e714fe`. The local trained integration also includes the available WL132 closure at `ccf38e54`. Windows RTX 5080, driver 610.88, Python 3.11.9, Torch 2.8.0+cu128, CUDA 12.8, Dr.Jit 0.4.6, Mitsuba 3.5.1 and Nsight Systems 2026.1.3. The C2 LearnK model is `a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c`. The matched runtime report stores original seeds, map identities, compilation observations, output boundaries and memory snapshots. The raw campaign also records GPU utilization and the reported clock state.

```powershell
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
$wl = 'experiments/ecro_frame135b'
$raw = 'results/frame135b/primary'
$env:D01_LOOP_RECORD = '0'
& $py "$wl/audit135b.py" capture $raw
& $py "$wl/check135b.py" "$raw/check_f.json" F
& $py "$wl/check135b.py" "$raw/check_e.json" E
& $py "$wl/measure135b.py" primary "$raw/primary"
& $py "$wl/measure135b.py" held "$raw/held"
& $py "$wl/measure135b.py" motion "$raw/motion.json"
& $py "$wl/measure135b.py" S128 "$raw/history"
& $py "$wl/measure135b.py" L132 "$raw/history"
& $py "$wl/profile135b.py" capture $raw
& $py 'experiments/ecro_diag134a/analyze.py' $raw
& $py "$wl/integration135b.py" "$raw/d3.json" 'results/int132/primary/train/d01_h2_s13211/model.pt'
& $py "$wl/jit135b.py" "$raw/jit.json"
& $py "$wl/review135b.py" $raw 'evaluation/135B'
```

The actual campaign uses the existing contention-gated hidden runner. The reviewer PDF is rendered from the same HTML with Microsoft Edge headless, a fresh private profile, GPU disabled, browser headers disabled and the package's A4 landscape stylesheet. The package contains dataflow diagrams, independent and combined timings, actual Nsight intervals, matched HDR images, integration results and a SHA-256 manifest.

[HTML report](../../evaluation/135B/index.html) · [Rendered PDF](../../evaluation/135B/index.pdf) · [Numerical evidence](../../evaluation/135B/metrics.json) · [SHA-256 manifest](../../evaluation/135B/manifest.json).

All eight pages were rendered and visually checked. Package QA verified page dimensions and order, local links, seven deliverable hashes and 40 raw-file hashes.
