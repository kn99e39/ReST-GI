# Worklog 134A — General optical execution overhead attribution (2026-12-17 KST)

## Scope and measurement freeze

The owner authorized a diagnostic follow-up to WL134 under the retained WL133A general optical pipeline. WL134A extends the previous overhead evidence and selects no new architecture. The local `ecro_lr3_adapter` checkout at `d46ef3f0` identifies the requested history. Its configured remote is `kn99e39/NeuralShaderDemo`, as recorded in WL134. WL134's sphere-specialized candidate results remain historical evidence.

The examination covers the general atom composition, receiver sink and retained camera excursion. Sphere BOUNCE and FIX, prism FIX and lens FIX use the same diagnostic method and the same general execution. The complete B_SPH update supplies a link to its fixed 64-order end-to-end cost. The declared sampling ranges, original checkpoint identity, parity, evidence tiers and timing boundaries are in [the frozen protocol](../../experiments/ecro_diag134a/protocol.json). WL132 runs are outside the intervention scope.

## Execution and source dependencies

| Source | Invocation and shape | Dependency and temporaries |
|---|---|---|
| `eval130.run_config`, `eval130._atoms` | Each source batch for each of two halves. FIX samples emitter atoms. BOUNCE reads room state and samples its delivery. Supplies object-local point, inward direction, face ID and incident RGB. | Original half seeds and incident flux scaling. Torch CUDA tensors. Per-batch completion waits and final maps/ledger copies are outside the isolated compose ranges and inside the full map update. |
| `compose130.compose_atoms` | Entry once, then up to 64 interior orders. Positions, directions and throughput `[N,3]`, face/TIR state and active masks `[N]`. | Each order consumes preceding geometry and continuation. Lost, absorbed, masked, trapped and exits are accounted explicitly. Geometry and response are run on dense rows. Shape of the predicate scalar is fixed. CPU consumes the current `act.any()` decision before the next order. |
| `response130.prior`, `features`, `Net.eval_fixed`, `decode_out` | Entry plus each interior order. FP64 kinematics, `[N,21]` FP32 feature state, blocks padded to 4,096 rows and learned two-column output, FP64 split weights. | Allocates padded input/output, runs four affine layers and three SiLU operations in each block, then decodes passive reflection/transmission and smooth TIR. Fixed-block evaluation preserves numerical and source semantics. |
| `compose130.Sink.put` → `ports128.Ports.coords` | Entry reflection plus one transmission group per interior order. Returns patch/bin `[N]` and fractional port coordinates `[N,4]`. | Sink consumes patch/bin only. `locate` and `frame` use host decisions for per-face occupancy, dynamic Boolean gather/scatter, UV and direction conversion. `LensPorts` groups the two cap faces and the rim in the same sink contract. `LensDomain.normal` and its rim path use their existing geometry implementation. |
| `compose130.Sink.put` → `geom121.room_hit`, `scene128.bin_index` | Once per exit group. Local-to-world transform, six-plane first hit, emitter blockage, five receiver faces, flat address `[N]`. | Exterior geometry follows current exit position/direction and scene. `idx[m]` and `flux[m]` materialize data-dependent rows. The family and grouped-order deposits repeat the same selection. TIR gets a distinct mask and tagged map. |
| `camopt130a.camera_half`, `smooth_chain`, `continuation`, `walk130a.walk_pt86` | Retained V1 camera run uses two camera chunks, each with a Torch chain and a downstream native walk. | Camera importance and reuse remain as retained in WL133A. Torch constructs and compacts exit rays, reads the sampled exterior field, sends float32 origins/directions through host NumPy, then pulls Dr.Jit results into Torch. The `camera_half` explicit chain barrier remains. |

The same general forward implementation was used for B_SPH, A_PRISM and L132. The forward composition and receiver sink use Torch CUDA. Camera continuation additionally crosses into Dr.Jit on host-staged arrays. The `[N]` dimensions of mask and index work, exact admitted exit count and caller CPU consumers determine where dynamic dependencies appear.

## Primary cost and correlated attribution

The complete B_SPH replay took **54.126 s**, including **50.908 s** for original-budget receiver maps and **3.218 s** for V0 frame execution. FIX and BOUNCE maps matched the retained archive bitwise at the stored precision. The complete range re-establishes the dominant cost boundary on this host. Historical repetitions and desktop conditions differ across WL134 and WL134A.

| Workload | Admitted rows | Uninstrumented median | Plain Nsight range | GPU busy union | Kernel count | GPU kernel sum |
|---|---:|---:|---:|---:|---:|---:|
| B_SPH BOUNCE | 2,048 | 475.0 ms | 620.3 ms | 51.2 ms | 39,577 | 50.5 ms |
| B_SPH BOUNCE | 16,384 | 501.7 ms | 727.0 ms | 60.9 ms | 42,435 | 59.9 ms |
| B_SPH BOUNCE | 205,985 | 881.7 ms | 1,290.4 ms | 244.7 ms | 69,930 | 237.2 ms |
| B_SPH FIX | 16,384 | 505.5 ms | 740.5 ms | 60.8 ms | 42,435 | 59.8 ms |
| A_PRISM FIX | 16,384 | 998.2 ms | 1,357.0 ms | 97.1 ms | 71,556 | 94.7 ms |
| A_PRISM FIX | 69,856 | 1,127.7 ms | 1,557.2 ms | 147.5 ms | 79,746 | 143.4 ms |
| L132 FIX | 16,384 | 983.8 ms | 1,236.3 ms | 311.7 ms | 60,309 | 310.2 ms |
| L132 FIX | 125,428 | 2,877.5 ms | 3,198.1 ms | 2,073.5 ms | 76,104 | 2,069.1 ms |
| B_SPH V1 camera | original | 1,097.3 ms | 1,461.7 ms | 295.0 ms | 57,192 | 269.9 ms |

The warm, five-repeat uninstrumented baseline uses synchronized outer boundaries. Each Nsight timing is an instrumented range and carries collection overhead. The sphere 16,384-row detailed annotation took 706.7 ms versus 727.0 ms for the single plain profiler range, while its production-size annotation took 1,601.3 versus 1,290.4 ms. Because of run order, clock and measurement variability the former sign does not show negative instrumentation overhead. The tracked report preserves both intervals and their kernel counts. B_SPH has high fixed work from entry and 64 orders, so eight-fold row growth between the two smaller sizes added 26.7 ms of untraced time. Lens at production scale instead spends a majority of the traced range with recorded GPU activity. These comparisons identify changes within this matrix.

The independent BOUNCE source regenerations produced different whole-input hashes despite replaying the historical seeds and matching incident energy to floating-point precision. A fresh regeneration comparison confirmed bitwise positions, faces and directions, with `1.91e-16` relative L1 in flux. FIX inputs were hash-identical. The supplemental locked-input confirmation serializes one original BOUNCE batch and feeds the exact saved tensors to uninstrumented and Nsight ranges at all three declared sizes. The original regeneration measurements and the separate locked-input timings both remain available.

In that exact-input confirmation, uninstrumented medians were 481.1 / 511.9 / 891.4 ms. Same-capture GPU activity unions were 50.46 / 60.40 / 240.86 ms, and the kernel counts repeated exactly at 39,577 / 42,435 / 69,930. The verifier passed 18 matched trace windows with largest observed trace output relative L1 of `5.49e-16`. Full B_SPH optical HIGH and RAW agreed with the WL134 control to `6.23e-17` and `1.64e-18` relative L1. No foreign compute process appeared in recorded contention samples. Windows desktop activity and launch clock variation remain in the recorded gate and efficiency limits.

The 16,384-row B_SPH plain trace contains 324.15 ms in launch API interval union, with the GPU outside recorded activity for 315.17 ms of those intervals. The same wall interval includes 91.22 ms in wait APIs and 60.90 ms of GPU busy union. The reviewer package partitions the span into GPU-only, wait-only, their overlap and neither. Kernel launch latency is API entry to GPU start, approximately 6.42 µs median and 126.82 µs p95 in this capture. There is no proof that all latency after API entry is removable. The CPU trace tracks the issuing thread and CUDA API, while Windows CPU scheduler states were excluded. Time outside CUDA calls includes implementation/framework work and any elapsed host scheduling delay.

In the annotated 16,384-row sphere BOUNCE sample, boundary addressing in `compose130.py:88` comprised 65 invocations, 182.38 ms host span, 9,685 kernels and 43.95 ms of waiting API duration. Geometry `room_hit` at line 91 contributed 139.59 ms host span and 9,945 kernels, with 1.96 ms in waits. Receiver address generation at line 92 contributed 75.67 ms host span and 6,305 launches with no identified wait API. Network blocks at `response130.py:170` contributed 54.52 ms host span and 2,340 kernels. The interior flight was 35.76 ms on sphere and increased on the lens. The port-address span was 694.90 ms on prism and 454.80 ms on lens at the same size. These exclusive CPU source spans include API calls. They cannot be added to their GPU work and do not isolate a semantic minimum. A separate Python call profile confirmed 65 original sink calls, 65 `Ports.locate` and `Ports.frame` calls each, and 390 room-plane calculations.

The deeper sphere annotation separates the per-face predicate from the later indexed blocks. At `ports128.py:137` and `:154`, indexed location and frame construction contributed 52.82 and 59.39 ms in exclusive host spans, with 260 and 195 waiting calls. The two `m.any()` predicate lines accounted for 65 waiting calls each. This confirms the traced address cost remains after G1's narrower predicate removal. The unused stacked four-coordinate output at `ports128.py:175` occupied 1.34 ms in the deeper trace. It does not explain most of the boundary-address span.

The largest warm Torch allocation-request counts were about 69.5k for prism FIX and 59.4k for lens FIX at 16,384 rows. The corresponding warm original ranges recorded zero CUDA device-allocation events. Torch reserved memory can retain large workspace from earlier sizes. Logical allocation bytes measure cumulative churn and have a different interpretation from instantaneous residency. In the plain sphere BOUNCE 16,384-row trace device-to-device copies totalled 114.75 MB, with 4,736 bytes from device to host and 3,120 in the opposite direction. The small readbacks, their ordering and the blocking dependencies are the performance concern on the forward path. The camera includes 258.08 MB D→H and 166.78 MB H→D across its entire range, including final field transport and output. The separate camera trace attributes the native walk to a 332.22 ms host span and the camera network block loop to 331.92 ms. The two explicit camera-chain barriers together measured only about 0.02 ms of CUDA wait in the detailed range. The measurements support a runtime boundary cost in the camera but cannot allocate all of the native walk time specifically to interoperability.

## Sink isolation and causal verification

| Workload, 16,384 atoms | F0 original | F1 empty sink | F2 capture | F3 original sink replay | F4 preaddressed deposits |
|---|---:|---:|---:|---:|---:|
| B_SPH BOUNCE | 510.23 ms | 163.46 ms | 162.75 ms | 342.04 ms | 2.67 ms |
| A_PRISM FIX | 1,025.05 ms | 287.75 ms | 294.18 ms | 719.01 ms | 2.69 ms |
| L132 FIX | 981.49 ms | 439.92 ms | 439.16 ms | 534.36 ms | 2.72 ms |

All 65 original sink calls preserve branch and order, with the same scene/medium binding. Captured position, direction, face, RGB and TIR arrays are kept in the original order. F1/F2 preserve the upstream energy ledger and RNG exactly and omit the original sink. F3 replays the original sink. F4 constructs the original ordered `index_add_` operands outside the timed range and replays only accumulation. F2 and F4 retain roughly 86 MB and 95–125 MB of logical tensor references, respectively. The replay comparators matched the three sink maps within `4.15e-16` relative L1. The timing controls show that the original sink is material and deposition with supplied addresses is small. Replay uses different storage pressure and scheduling, so these times do not form an additive decomposition.

| Counterfactual | Paired median elapsed change from original, sphere / prism / lens | Causal interpretation |
|---|---|---|
| G1 freezes the observed face-present answers only | −8.61 / −31.97 / −34.86 ms | **CAUSALLY_SUPPORTED** for the handled host predicate dependency. There were 130 / 650 / 390 actual decisions. The per-face dynamic indexing remains. The elapsed effect is smaller than the full boundary-address span. |
| G2 reuses the identical selected receiver index and flux tensors once | −13.51 / −32.99 / −13.02 ms | **CAUSALLY_SUPPORTED** for repeated dynamic index materialization in family/order deposits. The distinct TIR selection remains. |
| G3 freezes the original 64 continuation decisions | −7.32 / −16.27 / −5.60 ms | **CAUSALLY_SUPPORTED** as a small local cost. The hypothesis that this single loop predicate explains most of the original overhead is **FALSIFIED** on these batches. |
| Push volume from dispatch and geometry/receiver source decomposition | Correlated kernel and host API evidence | **MEASURED_ASSOCIATION** for the remaining gaps. The instrumented launches prove where work originated. The campaign includes no broad dispatch-removal counterfactual. |
| Device allocator and final atomic reduction as a primary bottleneck | No warm device-allocation events; F4 2.67–2.72 ms | **FALSIFIED** as the main sink bottleneck on these warm bounded ranges. Torch temporary construction and data-dependent copies remain visible. |
| Camera interoperability as its own bottleneck | Required D→H/H→D staging and longer native-walk source span | **MEASURED_ASSOCIATION**. Required native work, internal framework waits and interop remain partially overlapping. |

G1, G2 and G3 use eight rotated/reversed uninstrumented repeats and separate traced count replays per geometry. The reported changes are medians of paired elapsed differences. G1/G3 rely on the exact recorded predicate answers for this input. The diagnostic executions preserve the exit stream, ledger, RNG and receiver accounting. They establish local causal evidence for the dependency mechanics. They introduce no production execution path.

In the separate CUDA trace, G1 removed 130 / 650 / 390 synchronization calls on sphere / prism / lens, G2 removed 130 on each, and G3 removed 64 on each. G2 removed 650 kernels on each geometry. The agreement between call removal and the counterfactual distinguishes dependency costs from a ranking based only on launch volume.

The first causal attempt exited before timing because a dedented sink diagnostic was indented with method-body spacing. The corrected attempt completed sphere and prism, then stopped at the lens because its original `locate` and `frame` each contain two lexical tests. The final harness applies the same substitution to every matching original predicate while retaining each fixture's existing face grouping. Both failed logs and the partial sphere/prism report remain in `results/diag134a/primary`. The visible launcher was replaced at the owner's request. The lens trace and file were preserved and remaining workers used hidden process creation.

## Architecture review and remaining attribution

| Verdict | Finding | Scope |
|---|---|---|
| V1 Original execution-cost reproduction | SUPPORTED | Current complete reference and all declared Tier 1 ranges. |
| V2 CPU/GPU timeline attribution | SUPPORTED | Same-clock CUDA, CPU ranges and wait overlap. OS scheduling and uninstrumented trace-equivalent timing remain unresolved. |
| V3 Kernel-launch call-site attribution | SUPPORTED | Correlation IDs map operation groups to initiating source ranges. |
| V4 Python/Torch dispatch attribution | CONDITIONALLY_SUPPORTED | Strong repeated framework/API cost evidence. Exclusive Python compute and removable dispatch cost remain unresolved. |
| V5 Synchronization and dynamic shapes | SUPPORTED | Predicate and redundant materialization controls identify actual dependencies and limits. |
| V6 Allocation and transfers | CONDITIONALLY_SUPPORTED | Torch counters, CUDA memory events and transfer statistics separate reuse from churn. No device bandwidth or detailed temporary lifetime attribution. |
| V7 Internal response and geometry | SUPPORTED | Per-order source spans and GPU records. General finite work remains, especially larger lens geometry. |
| V8 Exit sink and exterior accumulation | SUPPORTED | Complete, empty, captured, original replay and preaddressed replay with matched upstream and map state. |
| V9 Causal diagnostic evidence | SUPPORTED | Local exact-input counterfactuals across three fixtures. |
| V10 Cross-geometry applicability | CONDITIONALLY_SUPPORTED | Common dependency mechanisms in sphere, prism and lens. Backend-specific geometry, rough and arbitrary meshes remain open. |
| V11 Evidence sufficiency for next mechanism | CONDITIONALLY_SUPPORTED | Prioritize testing general device-side addressing and fewer dynamic operations. The data cannot select an end-to-end runtime architecture. |

The next decision should target *representation-preserving execution of exit-boundary and receiver addressing*. It must keep exact position-direction correspondence, per-medium semantics, receiver identity and ordered branch ownership. Exact device-side face decisions or reusable address materialization could reduce repeated shape processing. Full-workload causality and memory traffic remain future validations. Geometry-specific shortcuts do not meet the general CoFLO requirement.

Batching exterior room-hit and receiver addressing may reduce repeated launch decomposition if exact visibility and source ordering remain valid. The annotated sphere span at 16,384 rows is roughly 140 ms for room hit plus 76 ms for receiver addressing. That is an observed opportunity boundary with transport work inside it, not a speedup prediction. Graph replay has dynamic shapes and CPU predicates as prerequisites. Fusion or device-side control may target these sites after the common semantics are designed and fixed. A broad allocator or atomic-only redesign has weak support on these workloads. A camera-specific interop experiment is a separate decision because the forward map path spends no time in Dr.Jit.

## Reproduction and review artifacts

Run from the repository root in the legacy Windows `external/8dna26/.venv-cu128` environment with CUDA 12.8, Torch 2.8.0, RTX 5080 / driver 610.88 and Nsight Systems 2026.1.3. The campaign launches profiling workers serially, records start-gate checks, exact child arguments, observed desktop contexts and active foreign compute samples. Diagnostics use `D01_LOOP_RECORD=0`; the baseline retains original seeds, source support and checkpoint hash from the protocol.

```powershell
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
& $py -u experiments/ecro_diag134a/campaign.py results/diag134a/primary
& $py -u experiments/ecro_diag134a/campaign.py results/diag134a/primary causal causal_trace deep_sphere_bounce
& $py -u experiments/ecro_diag134a/campaign.py results/diag134a/primary locked_bounce
& $py -u experiments/ecro_diag134a/analyze.py results/diag134a/primary
& $py -u experiments/ecro_diag134a/verify.py results/diag134a/primary
& $py -u experiments/ecro_diag134a/package.py results/diag134a/primary evaluation/134A
```

The primary freeze was `24a78a5b`, the repeat-envelope and correlated analysis addition `0b847a43`, hidden-worker correction `488fdb57`, causal freeze `2e4b7978`, controlled clone corrections `7ce8aeb1` and `8917fd63`, and locked BOUNCE confirmation `24709908`. The primary raw `.nsys-rep`, SQLite, JSON, `pstats` and frame outputs remain under `results/diag134a/primary`. The [HTML report](../../evaluation/134A/index.html), [rendered PDF](../../evaluation/134A/index.pdf), [numeric evidence](../../evaluation/134A/metrics.json) and [manifest](../../evaluation/134A/manifest.json) contain the call-site diagrams, matching performance and parity checks.
