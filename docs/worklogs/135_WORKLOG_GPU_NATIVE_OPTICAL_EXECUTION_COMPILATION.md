# WL135 — GPU-native optical execution compilation

## Prospective baseline

WL135 is available in the repository. The retained comparison is WL134C BD at `df579225`. Each independent camera estimator keeps its RNG stream, first-hit rule, depth and output ownership. The mixed historical schedule uses native room 64 spp, OPT1 16 spp, OPT2 256 requested samples per pixel and 32 domain-first camera spp at 512 × 512. OPT2 launches independent primary and continuation pairs in OPT1-sized groups. The additional schedules are historical with 1 camera spp and uniformly configured 1 and 4 spp. These schedules characterize sampling cost. Execution speedup comparisons will be made within a schedule.

The frozen C2 checkpoint, original room, optical domains, receiver maps, and all forward and integration contracts remain the source for camera comparisons. Prior evidence motivates compilation across multiple connected optical operations. The exact intervention and comparison protocol will follow the baseline and operation audit. Prior artifacts and WL132 integration work are retained.

## Stage A and B — baseline and target selection

All four points use the same 512 × 512 camera pose, learned checkpoint, same-scene maps and timer boundary. Times are warm medians in milliseconds. The native split and room-first optical columns are separate synchronized measurements. CPU output and combined-pass frame overhead prevent subtracting these independent medians from whole-frame samples to estimate an exact residual.

| Native / OPT1 / OPT2 / domain-first spp | Domain-first camera | Complete frame | Native split | Room-first optical | Optical exits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 / 16 / 256 / 32 | 1,025.3 | 2,983.8 | 687.3 | 1,190.2 | 3,004,077 |
| 64 / 16 / 256 / 1 | 348.2 | 2,295.7 | 685.6 | 1,188.1 | 93,672 |
| 1 / 1 / 1 / 1 | 350.3 | 570.4 | 129.0 | 12.4 | 93,672 |
| 4 / 4 / 4 / 4 | 383.9 | 614.9 | 133.4 | 21.0 | 374,784 |

For uniform 1 spp each pass traces 262,144 primary rays with its own seed. OPT2 separately prepares and queries 262,144 second rays, then admits the same room-hit pair predicate. Native NEE and BSDF rays still iterate under the original depth bound. At the historical settings native primary rays number 16,777,216, OPT1 primary rays 4,194,304, OPT2 primary/second queries 67,108,864 each and domain-first primary rays 8,388,608. First-hit classes determine the contributions. None of these budget differences is an execution speedup.

The WL134C 1-spp BD source capture attributes roughly 4,030 CUDA kernels and 47.8 ms of host span to learned feature creation, 1,476 kernels and 33.8 ms to fixed-block network evaluation, and 3,776 kernels and 50.5 ms to boundary response. Approximately 119.5 MB of recorded copy traffic is attached to host materialization of camera output arrays, which the frame comparison consumes. The Dr.Jit exterior walk has both original traversal and staging and remains distinct. Its modern zero-copy interface was unavailable in the retained Dr.Jit 0.4.6 environment and the earlier legacy attempt failed. Wholesale framework migration and CUDA Graph replay across host-dependent geometry are outside this candidate.

## Stage C — execution compilation design freeze

Schedule the smooth path from the existing domain intersection and normal interface, using the original physical Fresnel importance and Beer attenuation. The geometry and population at order k depend on earlier geometry, not on the deterministic learned branch weights. Store the ordered position, outgoing direction, affected sample ID, distance, absorption and response incidence. Preserve forward and reciprocal incidences, including zero TIR transmissions. Evaluate the frozen operator in tiles across orders with the same 4,096-row network GEMM shapes. Then use a per-lane CUDA event queue to replay throughput across every admitted order. The Torch replay ablation T isolates the combined tape and changed response dispatch from the native replay G. G builds the queue using exact sample and order indices and performs FP64 multiplication without fused multiply-add. The compiled queue does not perform allocation for additional paths or change the immutable transport representation.

The tape and queue are per camera chunk. A CUDA module persists per process/device, while no position, response, lane or address is reused between poses or after an edit. Existing receiver maps and the Dr.Jit walk remain consumed by the original continuation. Rough materials and unsupported response operators use the retained branch. The underlying geometry remains in the original Torch backend, including shape-specific geometry methods already present in the baseline. The same scheduling and replay code invokes sphere, moved geometry, absorptive prism and curved lens semantics through its domain interface. The four initial compact smoke scenes exercised matched unchanged outputs, and the prism control included 2,763 TIR interactions at V0. Primary and held comparisons are frozen by the comparison artifact.

## Primary execution economics

Revision `c870e3f0` ran four synchronized warm repetitions in rotated arm order. Values are median [min–max] ms. Native, OPT1, OPT2, domain-first sampling and output requirements stay matched within each comparison.

| Budget | Boundary | BD | T | G | BD/G |
| --- | --- | ---: | ---: | ---: | ---: |
| uniform_1 | camera | 353.2 [352.0–361.8] | 248.7 [246.8–255.4] | 245.7 [243.1–253.6] | 1.437× |
| uniform_1 | complete | 560.7 [557.5–564.5] | 458.2 [455.8–462.3] | 453.1 [452.0–457.0] | 1.238× |
| uniform_4 | camera | 380.2 [378.1–384.5] | 282.9 [282.1–283.6] | 281.1 [278.9–282.2] | 1.353× |
| uniform_4 | complete | 605.8 [602.4–610.1] | 509.1 [506.6–510.9] | 505.6 [496.9–509.0] | 1.198× |
| historical | camera | 1027.3 [1016.6–1029.7] | 842.6 [836.9–846.3] | 839.3 [837.0–845.2] | 1.224× |
| historical | complete | 2974.1 [2972.1–2992.6] | 2797.4 [2784.9–2800.5] | 2781.6 [2774.7–2786.1] | 1.069× |

At uniform 1 spp the tape and Torch replay account for 104.5 ms of the 107.4 ms camera reduction. The separate CUDA queue contributes about 3.0 ms at that boundary. The total uniform-1 gain is 30.4% for the camera and 19.2% for the complete frame. At the historical mix G saves 187.9 ms for the camera and 192.5 ms for the complete frame. The gain combines more compact response batching, response preparation outside the geometry loop, and replay of independent lane throughput. The native queue is a smaller addition within this combined path.

Fresh G at uniform 1 spp took 891.1 ms for its first complete frame, including 24.5 ms of standalone CUDA module compile/load accounted within it. Warm complete Torch peak allocation was 302.9 → 336.2 MB at uniform 1 and 2,686.5 → 2,686.5 MB at the historical mix. Warm allocated post-frame footprint was 66.6 MB on both arms. Reserved allocator memory was roughly 380 MB at uniform 1 and 3,307 MB at historical in the shared process. These figures cover the Torch allocator. The CUDA driver module and the native renderer have separate allocations. The peak tape/queue cost is query dependent. The experiment does not establish a general memory saving.

## Held geometry, material and per-query state

| Case | Boundary | BD median [min–max] ms | G median [min–max] ms | BD/G |
| --- | --- | ---: | ---: | ---: |
| A_PRISM/V0/uniform_4 | camera | 355.4 [354.9–357.9] | 304.8 [302.3–307.4] | 1.166× |
| A_PRISM/V0/uniform_4 | complete | 582.0 [578.0–601.2] | 533.0 [527.5–543.9] | 1.092× |
| A_PRISM/V0/historical | camera | 1294.7 [1288.5–1302.9] | 1227.1 [1221.7–1230.1] | 1.055× |
| A_PRISM/V0/historical | complete | 3734.0 [3732.4–3739.7] | 3663.9 [3655.9–3683.4] | 1.019× |
| E2_MOV/V1/uniform_4 | camera | 440.3 [418.5–450.6] | 318.7 [317.3–333.7] | 1.381× |
| E2_MOV/V1/uniform_4 | complete | 658.9 [633.0–670.4] | 572.7 [554.1–601.6] | 1.150× |
| E2_MOV/V0/historical | camera | 1073.9 [1070.0–1079.0] | 884.5 [882.9–894.2] | 1.214× |
| E2_MOV/V0/historical | complete | 3007.7 [2996.5–3011.1] | 2823.1 [2818.6–2827.6] | 1.065× |
| B_RSPH/V0/uniform_4 | camera | 1162.8 [1151.4–1171.4] | 1160.2 [1153.4–1162.5] | 1.002× |

The absorptive prism and moved geometry show positive elapsed evidence at the tested budgets. The rough branch is a control of retained routing and stochastic behavior. The compiled smooth response mechanism is not used on the rough control. All camera-oriented and complete outputs passed the frozen paired replay limits, with the original learned row count and exit population within each fixture. Focused sphere, prism and moved-sphere tests retained exact exit positions, directions, tags, ordered sample IDs, optical lengths, and per-exit weights. Empty-entry and forced-invalid-chord checks retained the original ownership and termination accounting.

The consecutive V0 → V1 → V0 → V1 sequence at uniform 4 spp took 419.5 [417.9–424.2] → 318.2 [313.9–319.2] ms for the camera and 664.1 [662.4–675.3] → 568.4 [562.2–572.0] ms complete (BD → G, median [min–max]). All paired poses passed and the outputs changed with the camera. The E2_MOV edit reused the resident checkpoint and loaded its authenticated archive in 142.4 ms, separately from camera execution. Binding the translated placement and current map view took 34.9 ms. The first post-bind frames took 973.3 and 766.6 ms. This is a one-frame readout observation per arm. Both consumed fresh current placement state and each query allocated its own event tape. The WL134C original-budget forward-map recomputation was 49.716 s and remains separate from this batch's archived-map binding and readout. No full-update improvement from changing forward reconstruction is measured.

Across primary and held complete frames, maximum paired relative L1 was 6.33e-17 for optical HIGH and 1.62e-18 for complete RAW. In compact exact path tests the only non-bitwise contract field was the terminal FP64 sum. Its maximum absolute difference was 8.89e-16 and all tests remained within the replay envelope. In the prism regular test 2,763 admitted interactions were total-internal-reflection events. Both variants preserve the original branch ownership, including zero transmitted throughput at TIR.

The original 64 spp/half S128 and L132 comparisons match both retained halves bitwise and preserve the archived R4a values. S128 is a room-first unchanged control with 17.01 effective spatial blocks. It remains **NOT_EVALUABLE** under the historical reference rule. L132 exercises the compiled lens-first camera path, preserves both lens-first and room-first components, and remains **ADEQUATE** with 541.36 effective blocks. The witness runner retains the historical O_CAM0 result alias for its BD control.

The native split has an independently addressed validation buffer for domain-first rays. Disabling its writes in a diagnostic-only probe makes that buffer zero and leaves the native room arrays bitwise identical at 1, 4 and 64 spp. The probe timings are single runs with no claimed elapsed gain. Every scored frame includes the original split.

## Nsight attribution and remaining work

The CUDA/NVTX profile provides stage and operation evidence. The independent uninstrumented data supports the speedup claims. The GPU runtime monitor listed a Python compute context with PID 30028 during the trace, while the actual renderer reported PID 66192. Its relationship to the trace could not be confirmed. The sampler recorded no flagged compute context during the baseline, paired timing, held and pose measurements. GPU busy duration refers to a union of recorded kernels/transfers and does not provide SM occupancy. CUDA API wait can overlap that union.

| Budget | Boundary | Arm | Kernels | CUDA syncs | Trace wall ms | GPU busy ms | GPU idle ms | CUDA wait ms | H→D MB | D→H MB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform_1 | camera | BD | 21355 | 580 | 441.0 | 43.1 | 397.8 | 24.6 | 5.3 | 123.9 |
| uniform_1 | camera | G | 12535 | 517 | 310.7 | 28.8 | 281.8 | 21.1 | 5.3 | 123.9 |
| uniform_1 | complete | BD | 23030 | 743 | 686.5 | 49.5 | 637.0 | 26.6 | 5.4 | 180.5 |
| uniform_1 | complete | G | 14210 | 1056 | 562.3 | 35.4 | 526.9 | 24.7 | 5.4 | 180.5 |
| uniform_4 | camera | BD | 22421 | 716 | 485.5 | 52.7 | 432.9 | 28.5 | 21.0 | 136.9 |
| uniform_4 | camera | G | 13928 | 653 | 357.9 | 40.2 | 317.7 | 24.9 | 21.0 | 136.9 |
| uniform_4 | complete | BD | 24098 | 1135 | 749.5 | 89.8 | 659.7 | 42.6 | 21.1 | 193.5 |
| uniform_4 | complete | G | 15605 | 1072 | 613.7 | 77.9 | 535.9 | 39.5 | 21.1 | 193.5 |
| historical | camera | BD | 54533 | 1423 | 1269.6 | 262.5 | 1007.0 | 152.5 | 168.3 | 258.7 |
| historical | camera | G | 38819 | 1297 | 1046.9 | 240.8 | 806.2 | 149.9 | 168.3 | 258.7 |
| historical | complete | BD | 67802 | 3252 | 3304.3 | 1722.0 | 1582.3 | 1394.5 | 168.9 | 365.7 |
| historical | complete | G | 52088 | 3126 | 3023.4 | 1695.3 | 1328.1 | 1386.4 | 168.9 | 365.7 |

At uniform 1 spp G preserves 93,672 exits and 187,344 learned inputs. It evaluates them as a tiled sequence of 46 fixed network blocks through one batched evaluation call. The annotated network block kernels fall from 1,476 to 414 and feature-preparation kernels from 4,030 to 30. The queue replay range takes about 0.28 ms of exclusive host span and its two associated kernels are the throughput replay and terminal reduction. Across the whole camera range launch count falls 41.3%, CUDA synchronizations fall from 580 to 517 and D→H remains about 123.9 MB. The full-frame uniform-1 synchronization count rises in the standalone capture, principally in the unchanged native split (129 versus 385 marked calls). The result does not support a general reduction in full-frame synchronization count.

In historical G the exterior Dr.Jit walk remains about 316 ms of exclusive source-marked host span and the fixed network block stage about 291 ms. Physical kinematics, attenuation, boundary geometry and dynamic population selection are still present. In particular the tape attenuation marker spans the Beer update and local directional operations. Its timing is a composite source interval and is not an attribution to absorption alone. GPU idle time also includes ordinary dispatch and scheduling outside active CUDA intervals. The evidence isolates large response-organization overhead at low spp, with real geometry, optical network arithmetic and native walk work still important at historical budgets. The old Dr.Jit runtime has a partial DLPack producer interface and lacks the modern device query. The original staged native traversal remains in use.

## WL132 portability

WL132 D01 calls the shared smooth excursion with object-local direction and position and consumes the exit list by exact order and optical event count. Its carrier, receiver maps, event labels and HIGH/XRI mapping remain owned by WL132. The legacy WL134C compiled receiver kernel requires int64 face IDs and is incompatible with the WL132 bridge's index dtype. The first integration attempt identified that boundary. The corrected smoke keeps WL132's native receiver implementation and attaches only the tape and queue to its smooth optical excursion. Loading the module before substituting the shared chain also keeps the standalone clone setup from seeing an already patched boundary. The compact contracts were rerun after this import-order correction. It leaves kernels, query arithmetic and the matched timing scopes intact.

The actual integrated pipeline used its existing C2 LearnK checkpoint, a 32 × 32, 1-spp SPH camera and the original physical room and bridge control. It admitted 36 domain-first lanes and 349 exits. All 140 frame component arrays and the XRI stack matched bitwise, with identical event labels, order histogram and XRI routing. Fifty-four CAM tags were nonzero. The local WL132 trained D3 carrier checkpoint was unavailable. This smoke establishes compatibility of the existing optical interface with the tested control carrier. Integrated D3 performance and its end-to-end dynamic behavior remain unmeasured.

## Architecture verdict — PARTIALLY SUPPORTED

Device-resident ordered replay and batched frozen response execution reduce the measured standalone camera overhead at identical sampling budgets. The effect transfers to the absorptive prism and moved scene. The learned operator, geometry semantics, required path families and historical fidelity are preserved within the tested scope. Most of the gain is already present with the tape and Torch replay, especially at low spp. The compiled queue has a smaller measured incremental effect.

The lowest scored complete frame is 453.1 ms, about 22.7 times the 20 ms target. The remaining physical geometry scheduling, native OptiX/Dr.Jit traversal, framework staging and required output materialization limit the current organization. The present experiment identifies activities with measured overhead and real retained transport work. A hardware or frame-time lower bound remains unmeasured. Full device scheduling, rough compilation, a general-purpose runtime, a trained integrated CoFLO path and production readiness remain open. The candidate is experiment-local.

## Reproduction and review

Retained baseline revision `df579225`. The matched comparison and mechanism froze at `c870e3f0`. The final local revision includes integration-scoped import changes, controls, profile and reviewer artifacts. RTX 5080, driver 610.88, Windows, Python 3.11.9, Torch 2.8.0+cu128, CUDA 12.8, Mitsuba 3.5.1, Dr.Jit 0.4.6 and Nsight Systems 2026.1.3. Main camera seed comes from the original WL134 protocol. The smooth checkpoint file hash is `a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c`. Fixture state, camera, budget, sampled counts and receiver-map SHA-256 values are in the numeric evidence. The actual campaign gated GPU work before synchronized runs and retained profiler records separately.

```powershell
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
$wl = 'experiments/ecro_gpu135'
$raw = 'results/gpu135/primary'
$env:D01_LOOP_RECORD = '0'
& $py "$wl/measure.py" "$raw/baseline"
& $py "$wl/contracts.py" "$raw/smoke.json" B_SPH A_PRISM E2_MOV B_RSPH
& $py "$wl/contracts.py" "$raw/final_contracts.json" B_SPH A_PRISM E2_MOV B_RSPH
& $py "$wl/bench.py" primary "$raw/primary"
& $py "$wl/bench.py" held "$raw/held"
& $py "$wl/bench.py" changing "$raw/changing"
& $py "$wl/witness.py" "$raw/history" S128
& $py "$wl/witness.py" "$raw/history" L132
& $py "$wl/native_diagnostic.py" "$raw/native_diagnostic.json"
& $py "$wl/trace135.py" capture $raw
& $py 'experiments/ecro_diag134a/analyze.py' $raw
& $py "$wl/integration.py" "$raw/integration.json"
& $py "$wl/interop_inventory.py" "$raw/interop_inventory.json"
& $py "$wl/package.py" $raw 'evaluation/135'
```

The package uses the pre-freeze compact smoke as `smoke.json` and the post-import-fix replay as `final_contracts.json`. The current interop inventory records Torch's DLPack consumer, Dr.Jit's producer export and its missing modern device query. The profile and duration stages use the original contention-gated harness `experiments/ecro_exec134b/run.py`. The package is printed from the HTML URL with Microsoft Edge headless, GPU disabled, a fresh temporary profile, browser headers disabled and the A4 landscape print stylesheet.

[HTML report](../../evaluation/135/index.html) · [Rendered PDF](../../evaluation/135/index.pdf) · [Numerical evidence](../../evaluation/135/metrics.json) · [SHA-256 manifest](../../evaluation/135/manifest.json).

The reviewed PDF has seven A4 landscape pages. All seven pages were rasterized and visually checked. The package check verified the final HTML/PDF relationship, page titles, local links, six deliverable hashes and 42 raw-file hashes.
