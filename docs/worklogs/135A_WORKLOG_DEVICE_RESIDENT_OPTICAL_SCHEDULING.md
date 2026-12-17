# WL135A — Device-resident optical scheduling

## Prospective scope and remaining barriers

WL135A directly extends WL135. The principal control is G at `e7f2a94d`, with the original learned checkpoint and each original sampling budget. The existing medium-aware domain, patch and port ownership, independent estimators and depth/termination policies remain the basis. No competing WL132 or main-session source is changed.

At uniform 1 spp, WL135's separate G camera trace reports 12,535 kernels, 517 CUDA synchronizations and about 123.9 MB D→H. Its optical scheduling repeatedly enters the host loop after device compaction and invalid-hit predicates. The tape active-list range records 64 waits, boundary work 64 and the combined attenuation/directional range 192. These ranges contain the physical query work as well as host administration. The native exterior walk, required array exports and sampled room work form separate boundaries. The previous trace attributed about 119.5 MB of camera transfer bytes to materialization of the tagged HDR image and associated arrays. The host code consumes these arrays to build complete RAW/HIGH and to return the scored tagged output. The old Dr.Jit stack still requires staged exterior continuation.

The targeted intervention compiles the existing convex-domain boundary queries and per-lane smooth state transition under one query interface. Count, stable indexing and emission allocate an exact compact event tape. The existing learned response tiles and throughput replay consume that tape. The amount of work follows the original stopping policy. The remaining host decision is at the camera-chunk allocation boundary. Candidate validity is established by paired state and render evidence.

The first compiled smoke preserved discrete event orders and face/TIR IDs, while two prism views changed native classification and camera radiance. The captured per-event comparisons located the first differences at FP64 vector normalization. A focused probe of the original Torch calculation identified the size-three reduction order as (x + z) + y for dot and norm, while the explicit convex plane dot retains (x + y) + z. The compiled vector reduction was corrected before confirmatory freeze. The initial paired differences and reduction probe are preserved.

## Execution design and comparison freeze

The exact geometry descriptor supplies current plane offsets and normals, sphere centers and radii, material attenuation and IOR. The same device state transition consumes ordinary WL128 convex geometry and the WL130B rim/cap backend. The latter binds its actual dense rim matrix and cap constraints. Shape families participate through their current boundary construction. The primary classifier and the original first-hit receiver semantics remain in place.

A device count pass walks each classified sample through the original smooth Fresnel/Beer importance test and all admitted interactions. A stable rank scan preserves order-major and then sample-major ordering. The host reads one compact layout vector per camera chunk to reserve exact event capacity. A second device pass emits into disjoint destinations with checked counts. This bounded duplicate traversal trades computation for compact allocation without a fixed-capacity dense event slab. Unsupported descriptor types and integer capacity use the retained tape path. Ordinary rough scattering remains in its original branch. A second count or device write that disagrees with the first pass cannot silently omit contributions. Descriptors and event arrays have query lifetime. Only the CUDA module is retained across queries.

The amended compact smoke matched discrete identity, faces and TIR; position and direction were bitwise equal on the smooth sphere, moved sphere, prism, absorptive fixture and original L132 local probe. The benchmark freezes G versus S with the existing WL135 budgets. All optical output arrays and native frame passes remain in the comparison. The baseline carries WL134C receiver addressing; integration tests use WL132's own receiver path. The older packed interop and full backend migration are outside the chosen intervention.

The initial measurement runner imported a same-named WL134B bench module through the legacy path setup, before any measured frame was produced. The corrected runner reads the unchanged WL135 budget table from the already loaded measurement module. The comparison JSON, compiled scheduler, frame arithmetic and fixture list remain as frozen. Failed entry-point logs are retained.

## Focused transport and historical fidelity

Final compact checks preserved bitwise sample identity, current faces, TIR, outgoing direction, position, path length, reverse incidence and absorption on the qualified smooth views. Prism exhibits TIR and per-channel Beer attenuation. The compact checks preserve both the zero-row result and terminal bookkeeping when the original chord threshold rejects the only interior flight. A deliberately low reservation cap rejects an oversized request before writing. A forced indexing-capacity condition exercises the clean fallback and returns the original group sizes. The rough sphere remains on the original stochastic branch at both checked camera poses.

Both S128 and L132 were replayed at their original 64 spp per half with authenticated maps, original independent half seeds and unchanged ROIs. Both rendered halves are bitwise equal to G. S128 uses the unchanged room-first path, has 17.01 effective blocks and remains **NOT_EVALUABLE**. L132 uses the same compiled scheduler through the full lens-first path, has 541.36 effective blocks and remains **ADEQUATE**. The candidate preserves both the lens-first and room-first camera components. The end-to-end lens readout took 64.69 to 40.07 s in this single original-correctness replay. That time snapshots its own historical boundary and is indicative rather than a repeated latency estimate.

## Source-correlated device and host accounting

The matched CUDA/NVTX traces are separate from the uninstrumented intervals. Wall, GPU busy, GPU idle and CUDA API wait are milliseconds. GPU intervals and host timings can overlap. Busy measures the union of observed GPU activity and does not measure occupancy. The sampler flagged one Python context, PID 5680, during the profile. The instrumented renderer reported PID 19568. The campaign did not establish their relationship. The uninstrumented timing and held runs use a separate GPU gate.

| Budget | Boundary | Arm | Kernels | CUDA syncs | Trace wall | GPU busy | GPU idle | CUDA wait | H→D MB | D→H MB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform_1 | camera | G | 12535 | 517 | 295.2 | 32.4 | 262.8 | 19.8 | 5.3 | 123.9 |
| uniform_1 | camera | S | 2525 | 195 | 142.6 | 22.4 | 120.2 | 4.7 | 5.3 | 123.9 |
| uniform_1 | complete | G | 14210 | 680 | 500.1 | 35.3 | 464.8 | 25.5 | 5.4 | 180.5 |
| uniform_1 | complete | S | 4200 | 734 | 355.4 | 24.7 | 330.7 | 9.1 | 5.4 | 180.5 |
| uniform_4 | camera | G | 13928 | 653 | 323.8 | 40.5 | 283.3 | 25.3 | 21.0 | 136.9 |
| uniform_4 | camera | S | 3906 | 331 | 169.5 | 28.8 | 140.7 | 9.4 | 21.0 | 136.9 |
| uniform_4 | complete | G | 15605 | 1072 | 546.6 | 76.6 | 470.0 | 41.0 | 21.1 | 193.5 |
| uniform_4 | complete | S | 5583 | 750 | 408.5 | 66.6 | 341.9 | 25.3 | 21.1 | 193.5 |
| historical | camera | G | 38819 | 1297 | 948.5 | 241.1 | 707.4 | 147.6 | 168.3 | 258.7 |
| historical | camera | S | 18709 | 653 | 653.4 | 219.0 | 434.4 | 120.3 | 168.3 | 258.7 |
| historical | complete | G | 52088 | 3126 | 2932.8 | 1715.0 | 1217.8 | 1429.4 | 168.9 | 365.7 |
| historical | complete | S | 31978 | 2482 | 2632.3 | 1682.8 | 949.5 | 1388.4 | 168.9 | 365.7 |

In the uniform-1 optical interval, G's annotated active-selection, boundary, and directional/attenuation scopes record 320 CUDA waits. Their exclusive host spans total about 151.0 ms across those three source ranges. S's geometry phases include count, rank, explicit layout readback and emit. Count and emit kernels together record about 0.99 ms of GPU work. The layout read reads 264 bytes once and records one CUDA wait. The outer host still supplies batch launches, allocates the buffers and passes them to the fixed response tiles. It makes no per-order transition decision. Uniform-1 camera kernel count falls from 12,535 to 2,525, while the fixed network block count (414) and exterior Dr.Jit walk kernel count (540) stay the same. The Dr.Jit walk remains about 105 ms of host span in each annotated run, including real traversal and backend activity.

The central transfer volume is unchanged. The camera output range accounts for 119,537,688 bytes, including 100,663,296 bytes for the [512,512,16,3] FP64 tagged radiance array. Emitter, coverage, optical-distance/room diagnostics and the small truncation output account for the other reported output bytes. The frame consumes tagged and emitter arrays and returns the full family-resolved record required by the scored comparison. The existing exterior walk still uses separately staged Torch/Dr.Jit ray and continuation arrays. The few per-order readbacks removed by S were chiefly control barriers. They contribute little to total bytes but block host progress. The former split-native diagnostic was already proved independent in WL135 and remains in all scored frames here.

## WL132 portability and reproduction

The real WL132 D01 entry point exercised the current scheduler and frozen C2 learned response with its original optical receiver implementation and physical surrounding carrier. At 32 × 32 and 1 spp, the test admitted 36 optical entry rays, 349 ordered exits and 54 nonzero optical camera tags. All 140 component arrays, the XRI stack, event labels and routing matched bitwise or exactly as appropriate. The candidate preserves the shared smooth-chain input and exit record. The local compiled program uses Torch CUDA on the existing backend and does not modify WL132. The trained D3 full-carrier run was unavailable. The smoke provides interface evidence within its actual scope.

The retained revision is `e7f2a94d`. The candidate and principal comparison froze at `df369a0f`. Runner import correction `3c83e8ba` precedes the matched uninstrumented measurements. The environment was recorded from the held process. The runner reuses the original C2 SHA-256 `a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c`, seed and configuration of the WL135 comparison. The same warm wall-clock envelope synchronizes the required Torch and Dr.Jit runtimes. The protected Nsight capture is a separate evidence tier. Current hardware, software, checkpoint/map fingerprints, stage counts, memory and comparison variables are in `metrics.json`. CUDA compilation uses NVRTC from CUDA 12.8 with FMA disabled globally. The dense historical lens rim query explicitly matches the retained GEMM arithmetic.

```powershell
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
$wl = 'experiments/ecro_sched135a'
$raw = 'results/sched135a/primary'
$env:D01_LOOP_RECORD = '0'
& $py "$wl/control.py" "$raw/contracts.json" contracts
& $py "$wl/timing.py" primary "$raw/primary"
& $py "$wl/timing.py" held "$raw/held"
& $py "$wl/timing.py" changing "$raw/changing"
& $py "$wl/control.py" "$raw/history" S128
& $py "$wl/control.py" "$raw/history" L132
& $py "$wl/profile135a.py" capture $raw
& $py 'experiments/ecro_diag134a/analyze.py' $raw
& $py "$wl/integration135a.py" "$raw/integration.json"
& $py "$wl/review135a.py" $raw 'evaluation/135A'
```

The package metrics preserve the candidate-development evidence alongside the final contracts. The matched reports use the checked final revision. Retained early output files `contracts_development.json` and `contracts_reduction.json` document the earlier FP64 regression and the corrected compact test. Use the hidden contention-gated runner `experiments/ecro_exec134b/run.py` for primary GPU commands. Print the package HTML file URL in Microsoft Edge headless with `--disable-gpu`, `--no-pdf-header-footer`, a fresh `--user-data-dir` and `--print-to-pdf`. The CSS selects A4 landscape. The review package links back to the run protocol and its raw hash manifest.

## Matched primary execution economics

B_SPH V0, 512 × 512, with four matched, rotated and synchronized warm samples in each row. Values are median [min–max] in milliseconds. The historical mixture preserves native / OPT1 / OPT2 / domain-first budgets 64 / 16 / 256 / 32. Uniform rows keep all four independent estimators at their given budget.

| Budget | Boundary | G | S | Saved ms | G / S |
| --- | --- | ---: | ---: | ---: | ---: |
| uniform_1 | camera | 249.0 [247.2–251.7] | 136.0 [131.0–140.7] | 113.0 | 1.831× |
| uniform_1 | complete | 478.1 [475.6–489.5] | 361.9 [358.5–365.5] | 116.2 | 1.321× |
| uniform_4 | camera | 284.0 [278.5–293.3] | 167.1 [166.2–171.3] | 116.9 | 1.699× |
| uniform_4 | complete | 538.1 [532.8–541.0] | 411.9 [409.7–415.0] | 126.2 | 1.306× |
| historical | camera | 848.2 [843.6–855.4] | 615.7 [611.1–620.1] | 232.4 | 1.377× |
| historical | complete | 2887.0 [2858.9–2894.3] | 2629.2 [2625.8–2639.1] | 257.9 | 1.098× |

At uniform 1 spp, S reduces optical camera median by 113.0 ms (45.4%) and full-frame median by 116.2 ms (24.3%). Both arms admit 93,672 exits and 187,344 learned rows. Uniform 4 spp admits 374,784 exits and the historical configuration admits 3,004,077. Group order, learned padding policy and retained network blocks are matched. The three complete pairs pass the original replay envelope. The 32-spp sphere optical HIGH and RAW relative L1 are 6.22e-17 and 1.65e-18 respectively.

Cold resident binding took 301.7 ms. S's first uniform-1 complete frame took 708.6 ms, including 79.0 ms to compile and load the new scheduler module. No global shader-cache flush was performed. The uniform-1 camera chunk has 9,108 entry lanes, a 40-byte geometry descriptor, 264 bytes of readback, and about 15.7 MB of named transient event/scan buffers. The largest historical sphere chunk accounts for 251.9 MB of these named buffers. Torch peak allocation was 336.8 → 337.2 MB at uniform 1 complete and 2,686.0 → 2,686.0 MB at historical complete. Historical camera-only Torch peak increased from 2,575.5 to 2,684.5 MB. Both arms retain 66.6 MB of allocated Torch memory after these frames. The allocator reserve and native-runtime memory have separate lifecycles. The device module is process-local.

The uniform-1 optical trace has 517 → 195 CUDA synchronizations. Its full-frame trace has 680 → 734 total synchronization calls because the unchanged native renderer ranges fluctuate between captures. This does not contradict the measured disappearance of per-order scheduling barriers. Full-frame elapsed gains come from four separate uninstrumented repeats. The optical CUDA busy and idle unions change from 32.4 / 262.8 ms to 22.4 / 120.2 ms in the separate trace. Remaining host-admin time cannot be equated with available hardware headroom.

## Held timing and material transfer

| Fixture / camera / budget | Boundary | G median [min–max] ms | S median [min–max] ms | Saved ms | G / S |
| --- | --- | ---: | ---: | ---: | ---: |
| A_PRISM/V0/uniform_4 | camera | 308.6 [302.9–325.4] | 186.8 [184.8–196.5] | 121.8 | 1.652× |
| A_PRISM/V0/uniform_4 | complete | 550.9 [543.5–565.4] | 431.3 [426.7–436.2] | 119.6 | 1.277× |
| A_PRISM/V0/historical | camera | 1261.8 [1244.7–1283.8] | 1015.8 [1015.4–1023.3] | 246.0 | 1.242× |
| A_PRISM/V0/historical | complete | 3764.7 [3760.6–3774.0] | 3533.9 [3526.4–3543.8] | 230.8 | 1.065× |
| E4_TSPH2/V0/uniform_4 | camera | 279.9 [277.5–288.3] | 164.8 [162.5–172.9] | 115.1 | 1.699× |
| E4_TSPH2/V0/uniform_4 | complete | 525.7 [521.2–527.9] | 407.4 [406.1–409.9] | 118.3 | 1.290× |
| E2_MOV/V1/uniform_4 | camera | 282.6 [280.2–284.7] | 170.6 [164.4–180.5] | 112.0 | 1.657× |
| E2_MOV/V1/uniform_4 | complete | 535.0 [530.6–535.7] | 412.9 [406.6–427.3] | 122.1 | 1.296× |
| E2_MOV/V0/historical | camera | 906.4 [904.8–926.0] | 667.9 [664.0–670.6] | 238.4 | 1.357× |
| E2_MOV/V0/historical | complete | 2939.9 [2918.9–3035.0] | 2748.3 [2690.6–2945.9] | 191.6 | 1.070× |
| B_RSPH/V0/uniform_4 | camera | 1174.1 [1169.4–1189.1] | 1171.6 [1166.3–1197.6] | 2.5 | 1.002× |

The same state kernel qualifies a non-spherical prism, the absorptive E4 scene and a rigidly moved sphere. Warm gains coexist with the different admitted ray populations of each fixture. The rough control executes the retained stochastic path without a smooth tape and tests compatibility. There is no rough acceleration conclusion. The maximum paired relative L1 across the measured complete primary and held frames is 6.314e-17 for optical HIGH and 1.644e-18 for RAW. Every evaluated complete and camera array passes the predeclared WL135 replay envelope. Remaining image differences are at the scale of FP64 accumulation.

The measured environment was Windows, Python 3.11.9, Torch 2.8.0+cu128, CUDA 12.8, Mitsuba 3.5.1, Dr.Jit 0.4.6 and NVIDIA GeForce RTX 5080 with driver 610.88. Integration and profiler logs preserve their scope separately.

## Pose reuse, geometry invalidation and architecture verdict

The resident V0 → V1 → V0 → V1 sequence at uniform 4 spp changed the camera median from 325.3 to 217.9 ms and the complete-frame median from 609.8 to 497.5 ms. All four paired outputs passed and the return to the original view agreed within the replay envelope. The actual moved-placement control measured archive loading separately at 148.9 ms and binding at 36.2 ms. First post-bind complete frames took 875.8 and 719.2 ms with G and S respectively, with matching optics and raw image. The point comparison uses current maps and the resident checkpoint. An original forward rebuild was measured in WL134C at approximately 49.7 s and is outside this WL135A readout and binding boundary.

**PARTIALLY SUPPORTED.** Compiled schedule control removes a substantial portion of the residual WL135 overhead across the tested smooth geometry families, while the learned representation and physical fidelity are preserved. At uniform 1 spp the matched complete-frame median is 361.9 ms. The exterior native walk, native room, required output and backend staging account for much of the remaining time. At historical sampling the learned blocks, original traversal, room-first work and native rendering retain real transport computation. The data distinguish the cost removed by scheduling from the work retained by this implementation. An intrinsic rendering lower bound remains unmeasured. A user-facing deployment, arbitrary geometry backends, full rough compilation and the trained integrated D3 path remain open. Candidate S remains experiment-local.

[HTML report](../../evaluation/135A/index.html) · [Rendered PDF](../../evaluation/135A/index.pdf) · [Numerical evidence](../../evaluation/135A/metrics.json) · [SHA-256 manifest](../../evaluation/135A/manifest.json).

The seven A4 landscape pages were rendered from the same HTML, rasterized and visually inspected. The final checks verified local links, page titles, seven deliverable hashes and 38 raw-file hashes.
