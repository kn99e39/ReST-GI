# Worklog 134C — Geometry-general camera-side execution optimization

## Prospective scope

The camera execution experiment begins from the retained WL133A smooth-response reuse on `ecro_lr3_adapter`. WL134B's forward evidence stays separate. The [measurement protocol](../../experiments/ecro_cam134c/protocol.json) fixes the retained maps, geometry, seed, frame interpretation and sampling. The 1/4/8/16/32 sweep changes only domain-first excursion spp. Native room 64 spp and receiver-map room-first 16/256 spp remain at the original complete-frame operating point.

## Authenticated original execution and low-SPP costs

The retained route is `run_optical.frame` → `walk130a.render_n_split` for native room → `camopt130a.opt_readout_ml` for room-first FIX/BOUNCE → `camera_half` for primary room/emitter/domain ownership → deterministic learned `smooth_chain` or stochastic rough excursion → `continuation` → both original receiver lookup and the OptiX/Dr.Jit native walk. The directly visible emitter, native room radiance, all optical branches and receiver contributions still enter their original estimands. The native split also computes an unused native domain-first diagnostic in the existing frame entry point. This batch retains that walker and accounts for its full cost. It does not claim that the full native span is avoidable.

The retained B_SPH isolated native-room median was about 729 ms and room-first about 1,283 ms under synchronized clocks. Resident setup before the first frame was 319 ms, and the first complete frame was 3,371 ms in the fresh process. Driver/JIT caches outside this process were not cleared. Domain-first warm camera execution increased from about 0.43 s at 1 spp to 1.18 s at 32 spp, while live interior rows increased from 84,564 to 2,712,501. From 1 through 16 spp the original camera ran a single sample chunk. Kernel launches in the annotated range rose from 22,623 to 28,615 and waits remained substantial. At 32 spp the original chunk boundary doubles the one-chunk orchestration. This is a measured regime change, not a fitted universal spp law.

In the retained 1-spp instrumented range, the native continuation walker occupied a 105 ms annotated host span, feature construction 49 ms, and optical compaction 39 ms. The learned response's evaluated work remains substantial at 32 spp, when fixed-block network evaluation and native walk each occupied about 292 ms in the annotated range. These spans include runtime activity and can overlap recorded GPU work. The low-SPP cost includes fixed kernel/API dispatch, chunk setup and result materialization alongside real traversal. Former native ECRO 1/4-spp timings have different rendered estimands and boundaries.

## B: share ordered camera lane selections

The original loop repeatedly performs Boolean compaction on the same live mask for position, direction, sample ID, path length, importance and arm throughput. B obtains one ordered device index list and gathers each state tensor with that list. It uses the actual current mask and the original classified primary entries. It preserves the order, invalid-chord handling, throughput, lane exit list, per-arm weights and sampling policy. The original per-chunk WL133A deterministic response reuse still applies to both arms. In the independent screen, B changed B_SPH optical time from 459.0 to 419.7 ms at 4 spp and 1,203.8 to 1,089.9 ms at 32 spp. The prism 8-spp screen was effectively flat at 465.5 to 467.8 ms. Output differences remain within the original repeat envelope.

## Runtime boundary and C correction

The retained continuation builds FP32 OptiX rays in Torch, stages origins and directions through NumPy, executes the Dr.Jit native random walk, then copies estimator radiance and first-hit classes back into Torch. The original 0.1 mm ray offset and native traversal work are preserved. On Dr.Jit 0.4.6 the modern `__dlpack_device__` export was unavailable. A separate legacy-export probe aborted in native reference-release code on the installed Windows stack. Its log and the failed initial C screen are preserved. The corrected C candidate packs the FP32 ray components into one owned host array, retains the native traversal and random stream, and stages packed FP32 radiance and int32 classifications. The original FP64 radiance accumulation resumes on the Torch device. Copies and their synchronization remain explicit. This route requires no cross-runtime shared-device lifetime assumption.

C and BC pass the matched numerical comparisons. In two paired repetitions, C changed the B_SPH optical median from 1,130.7 to 1,160.6 ms at 32 spp and from 433.0 to 428.0 ms at 4 spp. The 8-spp prism median was 476.5 to 460.1 ms with overlap in the two observed ranges. C is preserved as conditional evidence about materialization and transfer, with no general elapsed gain. In the retained return buffers RGB and class occupy 32 bytes per exit in the objects supplied to Torch. The packed route supplies 16 bytes and retains exact FP32 native radiance before FP64 accumulation. The reduction is local to return staging. It does not remove the original ray traversal or host boundary. BD therefore retains the original continuation staging.

## D: compiled receiver addressing and cumulative selection

The BC residual source capture retains the original room-first operation, which occupies about 1.26 s in the instrumented range. The original address call sites there launch 1,632 CUDA kernels. D compiles the already-established face-relative receiver bin calculation using the same bin widths, offsets, FP64 scalar reciprocal multiply, floor and validity checks. Metadata is 120 bytes for the tested layout, cached by device and by exact receiver partition values. Original first hit and visibility still determine the query. A change in layout creates a different binding. The path stores no pose-dependent addresses. The compiled receiver validation includes 20,388 boundary, invalid, empty or non-contiguous query rows with zero discrete disagreements.

The D screen independently preserved all complete output comparisons. Standalone D showed no 32-spp complete-frame benefit in the two-repetition screen, with medians of 3,206.2 ms for O_CAM0 and 3,264.1 ms for D. BD achieved 3,071.6 ms. BCD achieved 3,043.9 ms with a wider 2,981.1–3,106.7 ms range. Both B and BD are retained in the confirmatory table to measure D's incremental benefit directly. The batch does not use CUDA graphs across host-visible or dynamic-shape dependencies. The compile path uses installed CUDA 12.8 NVRTC, with no persistent custom renderer runtime.

## Reproduction and evidence boundaries

Use Python 3.11.9, Torch 2.8.0+cu128, CUDA 12.8, Mitsuba 3.5.1, Dr.Jit 0.4.6, RTX 5080 and driver 610.88. Capture tools use Nsight Systems 2026.1.3 CUDA/NVTX. Stage-0 freeze `a82ce8ca` anchors the camera-only baseline. The archive FIX/BOUNCE payloads are authenticated by file hashes and the frozen WL130 smooth seed-13001 SHA is `a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c`. The current branch retains the historical repository remote name `NeuralShaderDemo`. No earlier worklogs or raw artifacts are overwritten.

```powershell
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
$camera134c = 'experiments/ecro_cam134c'
$raw134c = 'results/cam134c/primary'
$env:D01_LOOP_RECORD = '0'
& $py "$camera134c/measure_camera.py" baseline "$raw134c/baseline" O_CAM0
& $py "$camera134c/measure_camera.py" capture $raw134c baseline O_CAM0
& $py "$camera134c/measure_camera.py" screen "$raw134c/screen_b" O_CAM0 B
& $py "$camera134c/measure_camera.py" screen "$raw134c/screen_c_packed" O_CAM0 C BC
& $py "$camera134c/measure_camera.py" capture $raw134c bc BC
& $py "$camera134c/receiver_check.py" "$raw134c/receiver_check.json"
& $py "$camera134c/measure_camera.py" full_screen "$raw134c/screen_d" O_CAM0 D BD BCD
& $py "$camera134c/measure_camera.py" scaling "$raw134c/scaling" O_CAM0 B BD
& $py "$camera134c/measure_camera.py" held "$raw134c/held" O_CAM0 BD
& $py "$camera134c/contracts.py" "$raw134c/contracts.json" BD
& $py "$camera134c/contracts.py" "$raw134c/interop_changing.json" C B_SPH A_PRISM
& $py "$camera134c/held_camera.py" "$raw134c/history" BD S128
& $py "$camera134c/held_camera.py" "$raw134c/history" BD L132
& $py "$camera134c/held_camera.py" "$raw134c/history" BD poses
& $py "$camera134c/held_camera.py" "$raw134c/history" BD update
& $py "$camera134c/measure_camera.py" capture $raw134c final O_CAM0 BD
& $py 'experiments/ecro_diag134a/analyze.py' $raw134c
& $py "$camera134c/package.py" $raw134c 'evaluation/134C'
```

The actual campaign wraps GPU child processes in the existing contention monitor. Stage A, the C failure/recovery and the D residual data have separate files. Performance and profiler evidence remains separate. The Nsight analyzer reports API wait intersection with GPU work and sources attached by correlation ID. Raw pass logs, geometry/frame arrays and `.nsys-rep` / SQLite outputs stay under the raw root.

## Campaign interruption and rerun

The user paused the GPU campaign after starting a game. The partial scaling directory and worker log were preserved separately. Following the user's resume instruction, the worker ran hidden, restarted the complete paired schedule from 1 spp in a fresh directory, and reused the existing contention gate. Only the restarted schedule contributes to the reported scaling medians. The interrupted directory is `results/cam134c/primary/scaling_interrupted/` and the pause timestamps are in `results/cam134c/pause.json`.

## Confirmatory camera and complete-frame measurements

B_SPH V0 at 512 × 512. Times are medians [min–max] in milliseconds over four rotated warm repetitions. The complete frame retains 64 spp native room and 16/256 spp room-first optical rendering at every row. O_CAM0, B and BD used identical camera samples, map contents, checkpoints and optical-order workload within each operating point.

| Optical spp | O_CAM0 camera | B camera | BD camera | O_CAM0 full frame | B full frame | BD full frame | Full ms saved | Full ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 375.6 [371.0–385.1] | 356.0 [348.5–358.7] | 352.8 [347.5–357.4] | 2430.1 [2422.0–2439.6] | 2408.7 [2404.4–2411.9] | 2344.9 [2339.0–2364.1] | 85.2 | 1.036× |
| 4 | 402.8 [396.5–411.0] | 380.0 [377.6–382.7] | 378.4 [373.2–383.5] | 2466.8 [2457.1–2473.4] | 2445.3 [2435.7–2452.8] | 2385.6 [2373.8–2392.3] | 81.2 | 1.034× |
| 8 | 447.1 [440.7–452.8] | 426.1 [420.9–457.6] | 422.6 [418.8–429.4] | 2518.5 [2510.1–2518.9] | 2484.7 [2475.4–2506.5] | 2430.3 [2411.7–2467.4] | 88.2 | 1.036× |
| 16 | 538.9 [535.2–548.9] | 508.5 [503.3–511.5] | 512.6 [504.2–532.2] | 2614.6 [2606.6–2627.8] | 2585.0 [2571.7–2604.2] | 2513.4 [2504.0–2517.4] | 101.2 | 1.040× |
| 32 | 1064.5 [1061.5–1075.1] | 1014.7 [1010.1–1027.6] | 1012.1 [1009.6–1014.0] | 3138.9 [3132.5–3141.7] | 3085.9 [3069.1–3095.9] | 3011.4 [2999.4–3025.0] | 127.5 | 1.042× |

| Optical spp | Entry rows | Interior rows | Exit rows | Evaluated learned calls | Evaluated learned rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9,108 | 84,564 | 93,672 | 130 | 187,344 |
| 4 | 36,431 | 338,353 | 374,784 | 130 | 749,568 |
| 8 | 72,851 | 675,618 | 748,469 | 130 | 1,496,938 |
| 16 | 145,794 | 1,357,516 | 1,503,310 | 130 | 3,006,620 |
| 32 | 291,576 | 2,712,501 | 3,004,077 | 260 | 6,008,154 |

The ordered lane lists reduce the paired camera median by 19.6–49.8 ms across the five points. BD saves 22.8–52.4 ms on the optical camera and 81.2–127.5 ms on the complete frame. D's incremental complete-frame benefit within BD is 59.7–74.5 ms against B across this sphere sweep. The corresponding optical-only BD versus B differences are small and include a 16-spp regression. The measurements qualify the cumulative combination and keep the independent D screen's elapsed regression visible.

At 1 spp, BD still takes 352.8 ms in the optical camera and 2,344.9 ms for the complete frame. At 32 spp, BD takes 1,012.1 ms in the optical camera and 3,011.4 ms for the complete frame. The lowest complete-frame median is about 117 times the 20 ms project objective. Historical standalone render times use a different workload. All five paired operating points satisfy the frozen replay envelope. At the historical 32-spp sphere pose, relative L1 is 6.19e-17 for optical HIGH and 1.63e-18 for complete RAW. Native room, emitter, coverage and truncation are bitwise identical in that full-frame pair. The nonzero paired differences are at the FP64 summation scale.

The resumed process bound resident state in 375 ms. Its first complete BD frame took 3,530 ms and included the first address-kernel bind and compilation as well as fresh renderer overhead. The isolated compile and load took 52.6 ms. The CUDA module is process-local and the 120 B receiver metadata is resident per exact layout and device. A layout change takes a new metadata entry. Optical lane indices and addresses are per query, and no camera image or address survives a pose change. This experiment retains each distinct layout for its process lifetime. Eviction and deployment beyond the tested layouts are open.

At 32 spp, maximum Torch peak allocation for the camera was 2,579.9/2,579.3 MB and for the complete frame 2,687.0/2,687.0 MB for O_CAM0/BD. Post-frame allocated/reserved memory was 66.6/2,936.0 MB for both. These are Torch allocator measurements, which exclude independent native-runtime allocations. B changes requests and data movement while the supply of warm memory and the dominant live tensors are effectively unchanged.

The restarted scaling gate observed three samples at 0% utilization. The monitor recorded 163 samples during the restarted sweep, with no foreign compute context in those samples. Normal desktop processes remained present. The Stage 0 and restarted session times are separate measurements.

## Held geometry, material and view comparisons

Times are medians [min–max] in milliseconds, with four rotated repetitions. The rough control exercises the changed primary selection and the original stochastic excursion at 4 spp. Its original smooth full-frame path is outside this control.

| Fixture | Optical spp | O_CAM0 camera | BD camera | O_CAM0 full frame | BD full frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| B_SPH/V0 | 32 | 1074.6 [1071.1–1084.5] | 1015.3 [1011.3–1026.4] | 3130.5 [3125.4–3135.8] | 3021.3 [3006.7–3046.0] |
| B_SPH/V1 | 32 | 1086.5 [1073.4–1094.6] | 1035.5 [1026.0–1073.2] | 3107.2 [3097.5–3114.9] | 2991.0 [2981.8–3009.8] |
| E2_MOV/V0 | 32 | 1135.6 [1124.4–1155.6] | 1089.2 [1071.4–1111.2] | 3183.9 [3179.8–3192.5] | 3067.5 [3053.8–3085.2] |
| E1_COL/V0 | 32 | 1085.6 [1073.9–1106.0] | 1026.1 [1023.5–1033.1] | 3140.1 [3136.2–3151.0] | 3020.6 [3014.7–3028.5] |
| A_PRISM/V0 | 32 | 1350.6 [1339.1–1374.6] | 1317.2 [1308.2–1323.6] | 3918.5 [3903.5–3925.0] | 3823.8 [3800.2–3836.0] |
| B_RSPH/V0 | 4 | 1160.4 [1155.8–1171.7] | 1159.1 [1155.0–1176.7] | — | — |

All held images passed the frozen same-input comparison. Across the five complete held frames, optical HIGH relative L1 was at most 6.20e-17 and complete RAW relative L1 at most 1.62e-18. The original non-optical room contribution remained bitwise identical in each complete pair. The paired arrays retain the four reflection/transmission order groups crossed with emitter, native, FIX and BOUNCE contributions, including per-channel energy and residuals. On the rough branch the camera medians overlapped and differed by 1.3 ms, which does not support an elapsed improvement there.

## Original concentrated-light witnesses

S128 and L132 were re-evaluated at the original 64 spp per half with their archived receiver maps, seeds, exposure and reference regions. Both retained halves matched the historical R4a arrays bitwise on each scene. BD matched both retained halves bitwise, with exact reflection for S128 and exact lens-first and room-first terms for L132. S128 used a 2,668-pixel ROI with 17.01 effective blocks and remains **NOT_EVALUABLE** by its historical physical rule. L132 used a 34,299-pixel ROI with 541.36 effective blocks and remains **ADEQUATE**. Paired preservation is exact for both. The single historical replays are correctness observations. Their times are recorded with their own readout scope and seeds in the numeric evidence.

## Consecutive changing cameras

The same resident model and map state rendered V0 → V1 → V0 → V1 at 32 optical spp. Outputs differed between poses as expected, and all four paired comparisons passed at both timing boundaries. Optical camera median [min–max] was 1,168.1 [1,157.2–1,172.4] ms with O_CAM0 and 1,115.8 [1,102.4–1,155.0] ms with BD. Complete-frame median was 3,345.1 [3,340.5–3,370.1] ms with O_CAM0 and 3,256.5 [3,213.7–3,263.9] ms with BD. The complete warm sequence saved 88.6 ms per frame by the median difference. The order of these four poses is part of this comparison. Its elapsed values are separate from the rotated fixed-pose measurements.

## Runtime attribution and remaining critical path

Final CUDA/NVTX captures are separate from the elapsed-time repetitions. The two arms used the same inputs in the capture campaign. Values below are milliseconds except kernel and CUDA synchronize counts and transfer MB. GPU busy is an interval union and GPU idle is its complement in the captured range. The wait and overlap columns report CUDA events inside that wall interval. The transfers include all traffic recorded in the camera range, including output materialization. Interop-only traffic is the subset attributed to handoff and native continuation sources.

| SPP | Arm | Kernels | CUDA syncs | Trace wall | GPU busy | GPU idle | CUDA wait union | GPU/wait overlap | H→D MB | D→H MB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | O_CAM0 | 22,623 | 967 | 450.8 | 43.1 | 407.6 | 37.5 | 1.1 | 5.3 | 123.9 |
| 1 | BD | 21,355 | 580 | 414.9 | 41.9 | 373.0 | 22.8 | 1.0 | 5.3 | 123.9 |
| 4 | O_CAM0 | 23,709 | 975 | 478.2 | 54.9 | 423.3 | 44.1 | 4.9 | 21.0 | 136.9 |
| 4 | BD | 22,421 | 588 | 448.0 | 53.3 | 394.7 | 26.8 | 4.5 | 21.0 | 136.9 |
| 8 | O_CAM0 | 25,339 | 975 | 528.1 | 79.4 | 448.6 | 57.1 | 17.8 | 42.0 | 154.3 |
| 8 | BD | 24,026 | 716 | 493.1 | 78.2 | 415.0 | 39.8 | 17.4 | 42.0 | 154.3 |
| 16 | O_CAM0 | 28,615 | 1,103 | 632.5 | 137.8 | 494.7 | 94.2 | 52.9 | 84.2 | 189.2 |
| 16 | BD | 27,272 | 716 | 595.8 | 134.9 | 460.9 | 75.2 | 52.4 | 84.2 | 189.2 |
| 32 | O_CAM0 | 57,219 | 2,197 | 1271.9 | 269.3 | 1002.7 | 188.1 | 105.0 | 168.3 | 258.7 |
| 32 | BD | 54,533 | 1,423 | 1194.0 | 264.7 | 929.4 | 151.3 | 104.9 | 168.3 | 258.7 |

The 1-spp camera still launches 21,355 kernels with BD, and the GPU has only 41.9 ms of recorded busy intervals in 414.9 ms trace wall. The main thread is outside the CUDA API for 213.0 ms in that range. This interval includes application execution and waits outside the observed CUDA API. It does not measure CPU compute alone. At 32 spp the learned network blocks launch 14,580 kernels and the exterior Dr.Jit walk 1,152 on both arms, while their host spans remain around 0.29 s and 0.30 s in the annotated BD range. Estimated GPU work grows with admitted optical rows, whereas host dispatch and chunk work are large at low spp. These spans and GPU activity can overlap.

In the 32-spp camera capture the original smooth compaction line took 80.8 ms of exclusive host span. B's gathers and explicit selection list took 12.8 and 14.1 ms respectively, with related masks reported separately. This supports a specific dynamic-shape savings mechanism. BD keeps native continuation staging, so total host/device bytes in the optical range are effectively unchanged. The fixed-output D→H materialization is substantial at 1 spp.

The separately traced room-first stage takes 1,262.8 → 1,202.8 ms. D cuts receiver-address kernel dispatches there from 1,632 to 17 and correlated kernel time from 61.2 to 2.2 ms. Room-first current first-hit work still submits 8,085 CUDA kernels and has about 871 ms of summed kernel time in BD. The native room stage is about 799 ms in its own trace. The trace records original room-first first hits, native visibility and native room work as leading complete-frame costs alongside the optical network and exterior continuation. The native room walker still produces its historical split, including a diagnostic domain-first output that the complete frame does not consume. The study measures that envelope without identifying a validated removal path for the diagnostic. Stage times, other workloads and overlap cannot be combined to estimate a shorter hypothetical frame.

## Actual geometry update and focused execution contracts

A resident C2 checkpoint from B_SPH was reused while binding the actual E2_MOV placement. Moved geometry binding took 3.4 ms, native receiver-map reconstruction took 49,716.1 ms at the original budget, and the current frame state took 145.8 ms to bind. Both reconstructed C2 maps matched the authenticated archived FIX and BOUNCE maps bitwise. The first update frames took 3,249.0 ms with O_CAM0 and 3,107.2 ms with BD, including first-use address compilation on BD. Adding those frames to their shared measured binding and reconstruction gives full geometry-update latencies of 53.114 s and 52.973 s respectively. The paired RAW relative L1 is 1.46e-18, and optical HIGH relative L1 is 6.13e-17. This is one controlled update per arm. The forward work accounts for most of the observed latency. The first update logging attempt compared unrelated archived arms and failed on a missing key. The log remains preserved and the corrected comparison covers the maps actually consumed by both frames.

The focused V0 → V1 → V0 replays cover ordered exit position, direction, optical order tag, original sample ID, traveled optical distance, per-arm throughput, and the exact states of both camera RNGs. This checks the same response and checkpoint on sphere, actual moved sphere, prism, rough sphere and absorptive E4_TSPH2. Its zero-input-green maps and camera path contribution are exactly zero in green. Separate controls inject an invalid interior chord and an empty optical entry group through shared runtime dependencies. The initial empty-group test injected only on one implementation and recovery exposed a test-record bookkeeping error. Both intermediate results are preserved. In the final replay, both arms receive the same classifier output and the test compares the recorded streams without mutating them. The packed C option also retains ordered paths, RNG states and paired outputs across actual consecutive sphere and prism camera poses.

## Architecture verdict and unresolved limits

B is a fidelity-preserving execution candidate across the measured smooth workloads, with a useful sphere reduction. BD is the best-supported cumulative candidate in the confirmatory sweep. D is justified as a contribution to the cumulative complete-frame path. The independent D screen has insufficient elapsed benefit to qualify a standalone adoption decision. Packed C saves return staging bytes but has mixed elapsed effects and is excluded from BD. The installed old Dr.Jit export path has no qualified device-resident exchange.

The experiment supports continued investigation of execution organization within the existing representation. Complete-frame latency remains seconds. Dispatch, dynamic selection and host staging have measurable overhead, and current first-hit, native room, learned response and native continuation retain necessary workload under this contract. The relative cost of a different runtime organization at equal workload is unmeasured. The experiment-local Python substitutions validate the mechanism atop the retained renderer. Long-lived compiled layout caches, a production implementation, arbitrary meshes, sustained interactive frame budgets and integrated CoFLO lifecycle performance remain open. Adoption remains the owner's decision.

## Reviewer package and reproduction

[HTML report](../../evaluation/134C/index.html) · [Rendered PDF](../../evaluation/134C/index.pdf) · [Numerical evidence](../../evaluation/134C/metrics.json) · [SHA-256 manifest](../../evaluation/134C/manifest.json).

The HTML is the print source. A local Microsoft Edge headless invocation with GPU disabled, a dedicated temporary profile and browser PDF headers disabled renders A4 landscape directly from the HTML URL. The PDF header title and page numbers are supplied by the HTML print stylesheet. The raw evidence remains under the local result root identified by the manifest. The repository package contains the matched frames, original witness ROI comparison, five-point timing plots and numeric measurements.

The GPU sampler flagged one Python context during each Nsight capture. The retained audit reports the captured CUDA process IDs separately. The campaign did not establish ancestry for the flagged contexts. The source and operation counts characterize the instrumented ranges, and the primary uninstrumented sweeps and held timings are the elapsed-performance evidence. Their contention samples contained no flagged compute context.

The PDF contains nine A4 landscape pages. All pages were rasterized and visually checked. The package check verified page titles, linked files, the current validation rows, six deliverable hashes and 77 raw-artifact hashes.
