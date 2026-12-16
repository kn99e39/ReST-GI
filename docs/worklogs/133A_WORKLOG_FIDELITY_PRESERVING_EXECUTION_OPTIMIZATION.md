# Worklog 133A — Fidelity-preserving execution optimization

## 2026-12-16 — Scope and Stage 0

The owner authorized a suffix batch following WL133 on `ecro_lr3_adapter`. The checkout starts at `dedec2dc`; WL133's profiling freeze is `9b587204`. The working tree has five unrelated, untracked WL132 execution files. This batch uses an experiment-local implementation and leaves those files alone. The checkout's origin is named `kn99e39/NeuralShaderDemo`; the experiment sources and history match the requested branch and freeze.

The functional workload is the WL126D E2P cohort, with ten sender patches and 16 Lambert receivers. D3_FF uses the dense half-A bank. D4_FF_native reads the historical relation rays at their existing support. The frame combines native LOW and native remainder with the learned cohort HIGH. WL126D's held-light and moved-receiver views are part of the comparison.

The optical workload is the WL130A smooth sphere in the checker room with the frozen WL130 C2_SMOOTH response. Camera paths read the FIX and BOUNCE receiver maps. The colour edit and sphere move carry different dependencies. A sphere translation keeps the material and local domain shape while changing exterior correspondence.

Original matched profiling runs use the unchanged WL133 entry points, the local RTX 5080 and the historical CUDA 12.8 environment. The protocol fixes tensor comparisons and timing boundaries before candidate qualification. Native LR3 provides contextual WL133 measurements.

The sender consumes model parameters and spatial/angular feature buffers. The spatial feature buffer comes from current patch coordinates. The angular grid comes from the arm's basis contract. Receiver weights consume model parameters, node features and the receiver's mass buffer. The receiver applies current albedo after contraction. Incident light, native/dense coupling and camera state enter downstream of operator construction. The historical E2 receiver initializes its mass from the original C1 Group even on the edit, whereas coupling projection uses the current geometry.

- Protocol `experiments/ecro_exec133a/protocol.json`.
- Historical raw evidence `results/prof133/primary/` and reviewer output `evaluation/133/`.
- Current run output `results/exec133a/`.

### Matched baseline replay

The unchanged `h2_133.py base` and `opt133.py base` completed successfully, in that order, using the original legacy virtual environment (Python 3.11.9, Torch 2.8.0+cu128, Mitsuba 3.5.1, RTX 5080 driver 610.88). Source inspection found no change to the historical transport or profiling entry points between the freeze and the start of WL133A. The close-out added the analysis script. The current raw JSON lives under `results/exec133a/baseline/`.

| Workload and interval | WL133 ms | Current replay ms |
|---|---:|---:|
| E2 D3_FF chain | 9.95 | 9.925 |
| E2 D4_FF_native chain | 9.53 | 9.519 |
| E2 256 × 256, 16 spp, three native tables + D3_FF readout | 19.64 | 19.71 |
| B_SPH V0, learned camera side, 512 × 512, 32 spp | 1,274 | 1,226 |
| B_SPH learned FIX/BOUNCE map and room-state construction | about 49,000 | 47,499 |

The WL133 analysis JSON hashes to `05552f8f02650b275d873defee16114ed6a0f598b54a95a07ca2b27bca3af20b`, matching the reviewer manifest. The B_SPH map artifact hashes to `a4c17fd607700ec48ab1e2de7a5d0a37485b2cb5fe63222ef6b6e5a51c0d2424`. The optical replay authenticated C2_SMOOTH seed 13001 file SHA-256 `a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c` and parameter digest `f8b7c31bc38f6db8c12adf6aa85e0b1058a1b9d6721b1875c54cce522853207f`.

The first Stage A launch request was rejected while the baseline still owned the GPU. The baseline exited successfully before a fresh process check reported zero compute processes and no running WL132 scheduler tasks. The Stage A invocation then passed the original idle gate. WL132 files and processes were left alone.

## Stage A — Frozen operator reuse

The candidate keeps the WL126D spatial and angular kernels and receiver contraction intact. A runtime owns one cached value per sender checkpoint slot and receiver basis. Dense and native arms share the FF sender and functional receiver within that runtime. The cache checks parameter and buffer identity, mutation counter, device and dtype, the sender's discrete basis configuration, matmul policy and deterministic mode. It operates with gradients and autocast disabled. A cache miss uses the original `kernels()` or `weights()`. Current light encoding, coupling, projection and receiver albedo remain evaluated on each input.

Protocol freeze `2fc2460a`; Stage A code freeze `bd8455b3`; lifecycle and device controls freeze `7527667b`. The confirmation command uses the original GPU gate followed by `external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_exec133a/run_functional.py a results/exec133a/primary_a --full-spp`.

Stage A passed all four qualified views at 1,024 spp per view. The controls exercised the second authenticated sender checkpoint, changed spatial features and receiver node mass, independent runtimes, device and dtype changes, and rejection of autocast. All four views compared sender, coupled action, projected incident state, learned receiver, individual rendered components, HIGH and RAW against independent same-seed replays. The E2 box edit preserved the sender's spatial features bitwise. Historical Stage D still constructs a new module during that edit, so the Stage A cache refreshes on the new instance.

| E2 interval | Original ms | Stage A ms | Speedup |
|---|---:|---:|---:|
| Warm D3_FF chain | 9.934 | 2.453 | 4.05× |
| Warm D4_FF_native chain | 9.509 | 2.029 | 4.69× |
| Warm fixture/held-light update, D3_FF, one readout launch | 59.876 | 52.253 | 1.15× |

One sender occupies 43,704,864 bytes. One receiver occupies 790,272 bytes. Both arms share those 44,495,136 bytes (42.43 MiB). The measured allocation increase was 44,495,872 bytes; the first build raised peak allocated Torch memory by 295,763,968 bytes over the starting allocation. Dr.Jit memory is outside this measurement. One cache refresh costs 7.634 ms and warm lookup of the sender and receiver together costs 0.0399 ms. The isolated chain measurements put break-even at the second use of a resident pair on both backends. The experiment has one distinct functional sender checkpoint pair resident and does not establish a sharing rate for a scene.

Disposition **RETAIN** for E2 functional-chain fidelity and warm execution. The initial geometry comparison increased monotonically across both segments (6.11–7.74 s in the original segment and 9.22–11.11 s in the candidate segment). This order-dependent run cannot isolate a Stage A geometry speedup. The Stage B comparison rotates the timing order and collects deferred owners outside the timed intervals.

## Stage B — Inference lifecycle

Candidate freeze `9911d4ce`. The E2 edit builds the original half-A bank with its original seeds and retraces the native bank. It consumes only the geometry columns that enter `Coupling`. The two reference targets, half B, sender queries and three flattened reference-ray objects remain in the historical path. The current edit computes sender spatial features from the new geometry. It reuses the sender instance when its features are bitwise equal and otherwise shares its frozen parameters with a geometry-specific buffer binding. The C1 receiver object remains resident. Native source updates evaluate the newly acquired source against the resident model, generator state, relation state and masks. A geometry edit rebuilds those geometry-dependent states.

Both geometry backends matched exactly on Qh, Pm, P1, hit addresses, seen mask and node mass. The four 1,024 spp paired checks passed through RAW. The maximum relative L1 against the archived WL126D learned cohort component was 2.56e-8 (D3_FF) and 5.91e-10 (D4_FF_native). The controls exercised both source configurations, the edited geometry, original C1 parameter digests and the native component tables. The original constructors still loaded their two bank halves, target objects, and flattened reference inputs.

| E2 update and matching readout | Original | Stage A | Stage A+B | B incremental | Cumulative |
|---|---:|---:|---:|---:|---:|
| Alternating fixture/held source, ms | 71.96 | 55.85 | 32.24 | 1.73× | 2.23× |
| Rebuild after T0→T1 edit, s | 6.922 | 6.842 | 3.351 | 2.04× | 2.07× |

These timing intervals include one 16 spp frame and use rotated ordering, six measured calls per arm and one excluded warm-up. The original WL133 dynamic trace includes extra diagnostic reacquisition and table calls; its 83.5 ms source update is a different interval. Stage B's matched build diagnostic measured historical EditCohort at 3.945 s, retained capture at 0.137 s and half-A tracing at 1.861 s. The removed reference artifacts are isolated collectively. The individual costs of half-B tracing, two target builds, sender queries and flattening remain unresolved. The historical Chain reload in the matched build took 367 ms; the replacement geometry-feature binding took 9.8 ms. Resident native checkpoint load and T0 geometry preparation took 10.0 and 69.7 ms respectively. Closing both backends and the frame under the same edit supports **RETAIN** for this experimental lifecycle.

## Stage C — Demand-limited sender contraction

The planned control reads the current CSR column set and preserves its per-row nonzero ordering and original weights. The contraction evaluates the Cartesian product of the needed spatial and angular indices, then gathers the original demanded entries. Full-output queries still use the unchanged operator, including historical diagnostics. A geometry edit creates a plan for the new coupling state. Tensor and image comparisons use the frozen 1e-6 relative scale, which is tighter than the FP32 worst-case accumulation error bound for the 1,152-term angular contraction. The stage requires measured incremental utility on each backend and reports the extra indexed angular materialization.

Stage C `917bdb91` passed on all four full-spp views. Both address sets changed on the geometry edit and both newly built plans passed. Measurements are over the previous qualified A+B chain under the same coupling backend.

| E2 backend | Full / evaluated / demanded coefficients per RGB channel | Previous / C ms | C speedup | Plan construction / residency |
|---|---:|---:|---:|---:|
| Dense | 282,240 / 102,420 / 29,160 | 2.447 / 2.300 | 1.064× | 1.665 ms / 24,090,784 B |
| Native | 282,240 / 32,310 / 2,644 | 2.040 / 1.648 | 1.238× | 0.699 ms / 92,136 B |

The original contractions total 1.128 G MAC per call. The restricted variants execute 0.506 G and 0.264 G MAC. Indexed angular subsets materialize an additional 15.7 MB and 5.0 MB respectively. Measured peak increments above the candidate's pre-call allocation were 36.8 MB and 14.4 MB. The p05–p95 intervals did not overlap on either backend. Warm-chain amortization from median differences requires about 12 calls after a dense plan build or 2 after a native plan build. **CONDITIONAL** for stable demand and sufficient runtime memory. Dense is a small marginal gain, while native preserves the existing limited native support. The readout test uses the qualified dense Stage C table. No coverage is inferred from the low consumption counts.

## Stage D — Readout orchestration

The WL126D throttle synchronizes Torch and Dr.Jit before and after every launch, including when its control file and duty cap are inactive. The historical per-launch ray seeds, sample counts, traversal, Dr.Jit pre-scatter evaluation and host-read barriers are retained in the candidate. The bounded change removes the outer inactive throttle barriers and binds the admitted light configuration once per readout state. The benchmark compares both single-launch and 1,024 spp readouts from qualified Stage A+B+C tables.

Stage D freeze `49d89f1e`. Checks passed on E2_T0_fix and E2_T1_L119 at 16 and 1,024 spp. At 16 spp the median changed 18.77 → 18.63 ms on T0 and 19.67 → 19.56 ms on T1. At 1,024 spp it changed 1,072.28 → 1,072.46 ms on T0 and 1,129.75 → 1,120.85 ms on T1. The p05–p95 intervals overlap. In the Nsight T0 16-spp ranges, CUDA synchronization calls fell from 28 to 24, runtime API calls from 114 to 100, and GPU busy time was 1.171 → 1.174 ms for five kernels in both arms. Both traces copied 4,724,624 bytes. The modest CPU-side intervention cannot explain or remove most of the host gap. **REJECT** for insufficient critical-path utility. Cumulative functional timing uses the original readout.

## Stage E1 — Smooth optical response reuse

Candidate freeze `52cd1ee6`. The repeat is the call supplying an arm's Fresnel weights directly after the first response supplies the common ray directions. Reuse requires the same immutable evaluated smooth response, the same direction and normal tensor objects and mutation counters, the same interface side and no random generator. The cache lives only inside the camera call. The alternative response queries on reversed directions remain separate. The response-call counter accounts for both original call sites and actual response evaluations.

All preserved path tags, coverage and truncated-energy comparisons passed on B_SPH, E1_COL and E2_MOV. B_SPH and E1_COL each dropped from 9,013,053 to 6,008,702 evaluated rows (390 → 260 calls), and the moved sphere dropped from 10,594,509 to 7,063,006. Camera-side medians changed 1,201.78 → 1,020.06 ms on B_SPH, 1,199.53 → 1,021.25 ms on E1_COL, and 1,269.64 → 1,072.66 ms on E2_MOV. The L132 WL130B lens-first witness also passed using its original camera, seed, 64 spp and FIX irradiance half. **RETAIN** for the smooth learned camera excursion.

## Stage E2 — Fixed-support RGB source basis

The receiver-map estimator's room proposal, entry geometry and smooth response direction are independent of RGB at fixed source support. Bounce atom compaction checks positive flux. A unit-RGB basis can contain an extra zero-contribution row for a target channel or a dark source. The smooth interaction consumes no random draw per response row, so the admitted zero weights do not shift a stochastic trajectory. The same per-channel absorption, free-space exits, sink and 64-order composition operate on the normalized sources.

The cache owns pre-cast FP64 receiver maps for each source and half. It scales RGB before the historical FP32 cast, half aggregation and source sum. Fixed scheduling and source geometry are part of cache provenance. The controls in `optical_e2_controls.json` fix the colour replay, two-emitter case, zero channel with absorption, source/domain/checkpoint invalidation, and the WL130B S128 BOUNCE floor-caustic readout. The source-map float32 scale bounds both the map and its positive linear readout.

E2 freeze `55ea2f9f`; confirmation checkout `c2c268ef`. The three original-schedule controls passed. FIX and BOUNCE maps matched bitwise for E1_COL, E3_MIX and the E4_TSPH2 zero-green case. The resulting RAW and tagged components had maximum relative L1 at most 7.17e-17; the largest absolute frame delta was 3.56e-15. The E1_COL complete recomputation also matched the archived maps bitwise. The E3_MIX source-only additions reproduced the complete two-emitter maps. The frozen per-order ledgers and RGB energy comparisons passed, including absorbed energy and exactly zero green flux in the absorptive control.

The S128 BOUNCE irradiance and first half floor-caustic readout matched the archived maps and output bitwise. Peak RGB was (0.96747, 0.96779, 0.96736), the centroid was (111.04, 126.90) pixels, and channel raster sums were (1,495.40, 1,462.55, 1,437.45). Pixelwise equality preserves the footprint and residual structure of this witness. The lens camera-side witness belongs to E1.

| Fixed-support workload | Unit-basis construction | Warm recomposition | Basis resident memory |
|---|---:|---:|---:|
| E1_COL, one source | 47.486 s | 10.731 ms | 283,118,880 B |
| E3_MIX, two sources | 97.407 s | 24.663 ms | 566,237,760 B |
| E4_TSPH2, one absorptive source | 47.247 s | 11.192 ms | 283,118,880 B |

For E1_COL V0, the original complete colour update took 50.779 s on its one original-camera sample. With E1 alone the two complete updates took 50.326 and 50.329 s. E1+E2 took 3.035–3.050 s, median 3.044 s. This is 16.53× incremental versus E1 and 16.68× relative to the measured original-camera observation. The cold unit basis plus the median warm frame totals 50.530 s. If a runtime also pays the full basis construction as an additional cost up front, the observed 47.28 s saving per warm edit recovers it on the second edit. Basis memory is linear in the number of fixed emitters at this receiver-map resolution. The measured construction peak for the single-source E1_COL case was 532,849,664 allocated Torch bytes, including other resident Torch state. Dr.Jit and OptiX storage lie outside that measurement.

Construction traced 3,303,273 FIX and 6,592,243 BOUNCE entry atoms for E1_COL's normalized source. The recorded maximum internal order was 64 in each map family. A warm colour edit performs zero receiver-map composition rows and still evaluates the qualified E1 camera-side path. **CONDITIONAL** on fixed geometry, source support and samples, unchanged medium state, deterministic smooth interactions, and acceptable cache lifetime and memory.

## Stage E3 — Rigid-update correspondence

The E1_COL basis rejected the current sphere move, a moved emitter, a change of absorption and a different frozen checkpoint. After the rigid edit the full exterior/receiver-map rebuild and E1 frame took 51.144 s. The existing intrinsic response remains usable on the new local input. Reuse of stored path correspondence would require a valid match of the actual current entry points and directions. **DEFER** individual optical trajectories on this edit. E1 is the qualified execution change on the rigid-update path.

## Stage F — Cumulative qualification

The functional comparison froze at `c2c268ef` and passed. It compared the actual original lifecycle to A+B+C with the original readout. Each source or geometry event used the D3_FF output and a 16 spp camera launch. Each arm had six measured calls in rotated order. Geometry timing includes the current dense and native coupling builds, current native state, fresh demand plans, source and rendering.

| Retained E2 path | Original median (p05–p95) | Optimized median (p05–p95) | Speedup |
|---|---:|---:|---:|
| D3_FF source update | 60.97 ms (56.93–64.74) | 27.49 ms (27.13–30.57) | 2.22× |
| T0→T1 geometry update | 5.370 s (5.343–5.488) | 2.675 s (2.625–2.723) | 2.01× |

The fresh process provides its own matched original medians. The Stage B phase gives separately matched incremental attribution. Summing the ratios from different phases would misstate the measured end-to-end gains. Final T0 native resident preparation and both demand-plan builds took 83.50 ms, with the checkpoint already resident.

The retained warm functional chain re-profiled at 2.277 ms on dense and 1.686 ms on native. Projection still took 1.542 / 1.378 ms, compared with 0.169 / 0.144 ms for the restricted sender grid, 0.250 / 0.036 ms for coupling and 0.102 / 0.111 ms for the receiver. These are individually synchronized intervals. The final chain issued 28 Torch-profiled CUDA kernels on each backend with 2.16 / 1.48 ms of aggregate CUDA kernel time in those instrumented calls. The original readout and the half-A geometry bank remain major costs in source and geometry events respectively.

Optical retained path E1+E2 reuses the basis on fixed-support edits. Camera-only updates and rebuilt rigid updates keep E1. After valid source recomposition, the frame readout accounts for essentially all of the remaining roughly three-second cost. The rigid update remains dominated by optical receiver-map construction. WL133's historical LR3 static frame at 1/4 spp was 0.674/1.22 ms, source update 6.43 ms and internal full rebuild 16.00 ms. Those intervals are contextual native measurements for a different workload.

### Scoped verdicts

| Finding | Verdict | Evidence boundary |
|---|---|---|
| V1 Intrinsic operator reuse | SUPPORTED | One frozen E2 sender operator pair shared across both coupling backends. |
| V2 Receiver-weight reuse | SUPPORTED | The frozen E2 node density and mass were reused with current incident state and albedo. |
| V3 Persistent inference lifecycle | SUPPORTED | E2 fixture/held-light and moved-box paths preserved their current-state outputs. |
| V4 Removal of training-only work | SUPPORTED | E2 inference omits the second bank and reference artifacts that the historical training path still uses. |
| V5 Demand-driven functional evaluation | CONDITIONALLY_SUPPORTED | Both existing support sets passed. Amortization and extra dense plan memory limit applicability. |
| V6 GPU orchestration improvement | NOT_SUPPORTED | The tested outer barrier removal did not establish a repeatable readout speedup. |
| V7 Duplicate optical response elimination | SUPPORTED | Same-response repeats in smooth forward camera chains, including the L132 lens check. |
| V8 Optical source recomposition | CONDITIONALLY_SUPPORTED | Fixed source support and samples, fixed absorption and smooth geometry. RGB and S128 matched. |
| V9 Internal correspondence reuse | NOT_TESTED | The rigid edit invalidates exterior correspondence. Individual trajectory reuse was deferred. |
| V10 Cumulative functional fidelity | SUPPORTED | Exact/replay-bounded outputs for the tested E2 cohort, including both relation backends and both lights. |
| V11 Cumulative optical fidelity | SUPPORTED | Measured smooth sphere, fixed-support RGB and absorption controls, rigid camera and sphere/lens witnesses. |
| V12 Cumulative execution economics | CONDITIONALLY_SUPPORTED | Local matched update and chain speeds, with cold-build amortization and memory conditions. |
| V13 Memory and scalability | CONDITIONALLY_SUPPORTED | Measured local residency and scaling by operator/source. Scene-level sharing and working sets remain unqualified. |
| V14 Transfer to the integrated H2 framework | CONDITIONALLY_SUPPORTED | The dependency rules transfer where the integrated interfaces match. Prototype reference construction is workload-specific. Integrated economics remain unmeasured. |

The largest removed costs were re-evaluating the frozen operators, building reference-only E2 geometry state on every edit, and replaying optical map construction for eligible source changes. The remaining E2 projection and readout costs do not establish a binding representation-capacity limit. For example, dense projection survives the sender MAC reduction from 1.128 G to 0.506 G, while low native coefficient consumption follows its existing coverage limitation. The measured result alone does not justify changing representation capacity. Remaining uncertainties are scene-level operator sharing, relation coverage and scalability, and the cost of full optical composition when geometry invalidates the maps.

### Records

The reviewer package includes execution paths, timing, memory, GPU trace summaries, paired fidelity figures and reproduction commands. Timing samples, numeric controls, rendered arrays and Nsight files are under `results/exec133a/`. [Reviewer package](../../evaluation/133A/index.md).

### Supplement — historical preparation detail

Freeze `4f57a334`. A separate synchronized trace of the original EditCohort resolves the artifact costs that the original Stage B timing grouped together. Capture and scene creation took 126 and 27 ms. The retained half-A bank took 1,616 ms. Avoided work was 1,648 ms for half-B tracing, 61 and 50 ms for the two target constructors, 148 ms for the sender queries, and 109, 76 and 6 ms for the three flattening calls. These individually bracketed intervals are attribution evidence, separate from the matched end-to-end timings. The unmodified training path evaluated both original reference targets on the edit in 83 ms. Their shapes were `[16, 21]` and all reference and sender values were finite. The used native glossy checkpoint `ecro_s8601.pt` hashes to `9d332cd61a7118bd39c1a042121c2b0a4917c869649ca7b5d033686bf98be978`.

### Supplement — retained optical camera and rigid entry audit

The B_SPH V1 camera-only frame went from 3.159 to 2.979 s. The V1 learned-camera component matched within relative L1 7.56e-17. In the separately synchronized retained camera range, the smooth chain cost 632 ms and continuation 306 ms, including 253 ms of native walking. Among the 4,194,304 first-chunk camera lanes for V1, 144,574 saw the domain first at T0 and 141,282 did at T1. All 10,400 lanes where both views hit the domain first changed their object-local entry point, with median displacement 0.510 m. Their incident directions agree under translation. This confirms that preserving the internal domain and the direction alone is insufficient for reusing those camera trajectories.
