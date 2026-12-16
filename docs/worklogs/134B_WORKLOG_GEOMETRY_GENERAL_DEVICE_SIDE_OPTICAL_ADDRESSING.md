# Worklog 134B — Geometry-general device-side optical addressing (2026-12-17 KST)

## Scope and prospective freeze

The owner authorized an experiment-local execution follow-up to the WL134A causal diagnosis. The checkout was `ecro_lr3_adapter` at `2986e172`. Its remote records the historical `kn99e39/NeuralShaderDemo` name. The retained source, response hash and history identify the intended ReST-GI checkout. Existing WL132 files belong to separate work.

The [protocol](../../experiments/ecro_exec134b/protocol.json) fixes the same general 64-order exact-atom composition, original retained smooth-camera path, and unchanged FIX, BOUNCE, TIR and grouped-order ownership. The discrete-address acceptance criterion precedes candidate output. WL134A's locked BOUNCE input makes controlled comparisons exact despite roundoff in seeded room-state accumulation. Final fidelity and economics are judged together after the independent mechanisms are measured.

## Original execution and Stage A

Original FIX and BOUNCE acquisition feeds local boundary position, primitive, incoming direction and RGB into `compose130.compose_atoms`. Entry reflection and every admitted transmission call `Sink.put`. The sink computes boundary patch/bin and deposits the boundary histogram, transforms the exits into the current world frame, queries the exterior path and visibility, and deposits the receiver family, separate TIR tag and grouped-order maps. The receiver family and grouped-order maps used identical masked receiver addresses and flux. Stage A builds those exact tensors once per original sink call and retains the distinct TIR mask and original ordered `index_add_` sequence. Nothing is retained across branches, orders or calls.

The fresh complete B_SPH O0 run took 54.202 s. Archive FIX and BOUNCE arrays reproduced bitwise. The Stage A development comparison at 16,384 rows measured O0/A wall-time medians of 528.47/517.50 ms on sphere BOUNCE, 527.90/513.89 on sphere FIX, 1,039.97/1,023.65 on prism and 1,002.91/1,000.60 on lens. Independent repeats vary, particularly for the smaller lens differences. Typed arm records preserve matched numerical comparison and allocation counters.

## Stage B seam correction

The first dense descriptor candidate preserved discrete addresses for 1,064,960 observed exit rows in each of B_SPH, A_PRISM and L132. The synthetic prism seams exposed 480 patch changes in 8,000 states, including face 0 at the midpoint of an edge. The original Torch CUDA scalar division uses reciprocal multiplication. The dense code used tensor division and crossed an exact grid boundary by one rounding step. The corrected candidate stores the original scalar reciprocals in the descriptor and applies the original operation order. All first-version seam evidence is preserved in `results/exec134b/primary/stage_b_audit.json`.

The corrected direct comparison matched every evaluated patch and angular bin in all three captured exit streams and in 20,800 constructed seam states across both sides. Boundary evaluation uses one row-wise method with descriptors for planar grids, one-cell faces, spherical bands and caps. The descriptor precomputes the original patch reference tangents and carries the original normal parameters, addresses and angular resolution. The query evaluates the current position and direction. The fractional coordinates of single-cell faces do not enter the sink and are outside the candidate output. The interior response, exact 64-order loop and exterior primitive geometry remain the original implementations.

## Stages C and D development

Stage C binds each emitter position once for the existing exterior backend. It consumes that backend's current world-ray hit, visibility, face and coordinates, then quantizes a coordinate pair once and looks up receiver dimensions and offsets by current face. No exterior hit is cached. The direct C audit preserved all first-hit identity, coordinates and selected receiver indices/weights across 3,194,880 exit rows. It includes duplicate destinations, the zero-RGB check, receiver seams, missed rows, an actual rotated/translated current query, stale-placement rejection and a changed emitter. Descriptor storage is 144 bytes per one-emitter scene for C and 944 / 1,216 / 78,688 bytes for B on sphere / prism / lens.

Stage C's annotated ABC traces located the original `dom.normal` path in `compose_atoms` at about 33 ms sphere, 104 ms prism and 273 ms lens, plus larger geometry-specific flight work. The local D candidate was frozen separately at `76de632a`. Its NVRTC kernel assembles only existing unnormalized normal inputs from the same per-face data. Torch performs the original normalization. This replaces repeated interior face tests and temporary indexed input construction without new flight geometry. The original source and camera do not use the interposition. The first process compilation and module load took 294.4 ms.

| 16,384-row development workload | ABC median ms | ABCD median ms | Direct normal differences | Ordered exit stream |
|---|---:|---:|---:|---|
| B_SPH BOUNCE | 381.60 | 365.60 | 0 | Exact |
| B_SPH FIX | 375.14 | 357.67 | 0 | Exact |
| A_PRISM FIX | 510.67 | 441.39 | 0 | Exact |
| L132 FIX | 655.55 | 535.85 | 0 | Exact |

All four D development regimes keep original RNG and ordered energy ledgers. The rough branch uses the original stochastic response and consumes an identical RNG stream. ABCD proceeds to the full held comparison. This is an evidence selection for the experiment. A graph spanning the whole composition would still encounter data-dependent receiver selections and per-order host predicates. D compiles only the current normal-input operation.

The same order-7 exit group gives the following direct substage medians. The bound light avoids repeated conversion and transfer. Its effect on flight time is small and mixed because C preserves the original exterior solver.

| Workload | Boundary O0 → B | Exterior flight original → bound emitter | Receiver address O0 → C |
|---|---:|---:|---:|
| B_SPH BOUNCE | 2.042 → 0.987 ms | 1.609 → 1.545 ms | 0.903 → 0.252 ms |
| A_PRISM FIX | 7.673 → 0.953 ms | 1.427 → 1.517 ms | 0.828 → 0.266 ms |
| L132 FIX | 5.018 → 1.007 ms | 1.434 → 1.420 ms | 0.787 → 0.251 ms |

The development trace counted 42,435 → 41,785 sphere, 71,556 → 70,906 prism and 60,309 → 59,659 lens kernels for O0 → A. The 650 fewer launches and 130 fewer copies for each geometry reproduce the WL134A dependency. That session observed a second Python context during profiling. The profiler timing is observational and is reported separately from uncontended synchronized comparisons. A final correlated capture repeats the source attribution with ABCD.

## Confirmatory matched-size economics

| Workload and admitted rows | O0 median ms | ABC median ms | ABCD median ms | O0 / ABCD |
|---|---:|---:|---:|---:|
| B_SPH BOUNCE · 2,048 | 493.40 | 373.10 | 349.96 | 1.41× |
| B_SPH BOUNCE · 16,384 | 522.61 | 393.63 | 374.83 | 1.39× |
| B_SPH BOUNCE · 205,985 | 918.80 | 795.06 | 770.01 | 1.19× |
| B_SPH FIX · 16,384 | 534.01 | 403.45 | 385.52 | 1.39× |
| A_PRISM FIX · 16,384 | 1,042.60 | 543.68 | 454.03 | 2.30× |
| A_PRISM FIX · 69,856 | 1,156.56 | 641.70 | 564.68 | 2.05× |
| L132 FIX · 16,384 | 1,008.58 | 678.08 | 538.41 | 1.87× |
| L132 FIX · 125,428 | 2,858.87 | 2,524.55 | 2,332.71 | 1.23× |

All compact arms pass the prospective floating repeat-envelope comparisons for the numerical maps and ledgers. The checked Stage D row sets contained 4,325,376 original entry or exit normal queries with zero component differences. At 16,384 rows Torch allocation requests fell from 42,372 to 32,947 on sphere BOUNCE, 69,506 to 40,367 on prism, and 59,362 to 36,655 on lens. The matched maximum allocated peaks for each of those batches were identical within the Torch accounting. Peak was also unchanged on production-size lens, about 3.32 GB. The mechanism reduces temporary churn and waits. It does not reduce the dominant retained buffers or optical state size.

| Final O0 → ABCD trace, 16,384 rows | CUDA kernels | Copies | Stream synchronization calls | CUDA wait union ms |
|---|---:|---:|---:|---:|
| B_SPH BOUNCE | 42,435 → 32,620 | 2,010 → 840 | 1,557 → 387 | 76.46 → 18.53 |
| A_PRISM FIX | 71,556 → 40,042 | 6,508 → 712 | 5,927 → 387 | 281.17 → 18.35 |
| L132 FIX | 60,309 → 36,330 | 3,851 → 712 | 3,526 → 387 | 366.94 → 71.13 |

The 24 final plain/annotated synchronized ranges preserve numerical parity. The observed exterior-query span remains largest across the three ABCD annotations. Prism also retains a 122.1 ms original interior-flight span. Network blocks remain material. These ranges show overlapping CPU API and GPU activity. A second Python compute context was observed only in the two Nsight captures, so their durations remain observational. The primary uninstrumented matrix and full updates recorded no foreign compute context.

## Original-budget update evidence

Each row is one synchronized complete replay with the original camera settings. Setup includes the actual experiment binding for that replay. The separately repeated paired compact comparison supplies the small- and production-batch variability estimates.

| Scene | Arm | Binding ms | Receiver maps s | Frame s | Complete s |
|---|---|---:|---:|---:|---:|
| B_SPH | O0 | 1.459 | 51.036 | 3.165 | 54.202 |
| B_SPH | A | 0.008 | 53.452 | 3.267 | 56.719 |
| B_SPH | AB | 2.257 | 48.267 | 3.204 | 51.474 |
| B_SPH | ABC | 1.942 | 45.061 | 3.197 | 48.260 |
| B_SPH | ABCD | 44.411 | 44.308 | 3.352 | 47.704 |
| E2_MOV | O0 | 0.008 | 53.420 | 3.479 | 56.899 |
| E2_MOV | ABCD | 82.036 | 45.464 | 3.337 | 48.883 |
| E4_TSPH2 | O0 | 0.008 | 54.664 | 3.280 | 57.945 |
| E4_TSPH2 | ABCD | 78.167 | 44.195 | 3.249 | 47.521 |

ABCD reduces B_SPH's complete update by 12.0% and the actual E2_MOV edit by 14.1%. The sole A full replay was slower. The compact improvements therefore cannot be projected unchanged onto the original-budget update. Peak Torch storage in measured static map construction was approximately 569.3 MB for all arms. The numerical boundary descriptor hash is identical before and after the rigid edit. Each run binds its own current placement and evaluates fresh sources and receivers. The experiment's binding lives over a single immutable scene revision. In-place mutation of geometry without rebinding is outside this contract.

Rebinding the static cumulative candidate occupied 44.4 ms in the measured process, including a 42.0 ms normal module setup after earlier development. The E2_MOV setup measured 82.0 ms. The first D process saw a 294.4 ms compile and load. These are measured process construction intervals. Driver code residency outside Torch allocator accounting is unresolved. No compiled result holds trajectory, receiver address or per-query state between compositions.

E4 used source RGB `(37, 0, 19)` and the original Beer attenuation, with a 17.99% shorter complete replay. The same geometry-only boundary descriptor serves the queried sphere. Medium, absorption and response are evaluated by the original compositor.

The final FIX and BOUNCE maps of all three original-budget workloads matched O0 bitwise at stored precision. Optical HIGH relative L1 was `6.18e-17` for B_SPH, `6.28e-17` for E2_MOV and `5.81e-17` for E4_TSPH2. The corresponding complete RAW differences were `1.63e-18`, `1.49e-18` and `8.01e-19`. E4's green maps remained exactly zero. The maximum RGB ledger closure error among those cumulative replays was `5.47e-16`. TIR tagging retains the historical subset accounting.

## Historical concentrated signals

Both S128 BOUNCE halves and both L132 FIX halves reproduced the authenticated retained output pixelwise. L132 keeps the original lens-first plus room-first measurement. Each half uses 4,194,304 source samples and 64 camera spp. The original exposure, ROI and reference controls are preserved. The paired ROI relative L1 is exactly zero for both workloads. The historical L132 metric is ADEQUATE, with debiased L2 zero, SE `0.0022454` and `541.36` effective blocks. The S128 historical metric remains NOT_EVALUABLE on its own, with `17.01` effective blocks against the minimum `20`. Its paired exactness directly measures preservation of the evaluated caustic. The original pooled qualification remains historical evidence.

E3_MIX's original two-emitter RGB basis reproduced the archived FIX and BOUNCE maps bitwise. Building it with ABCD took 90.679 s and retained 566,237,760 bytes. Warm RGB map recomposition measured 25.916 ms and the warm single-emitter-colour edit through frame generation measured 3.426 s. Recolour uses the established basis, and the test rejects changed source support. The persistent RGB field is the retained WL133A mechanism.

## Final scoped mechanism assessment

| Arm | Fidelity and dynamic scope | Runtime, memory and implementation | Disposition |
|---|---|---|---|
| A | Exactly reuses the selected current receiver payload for the same family/order semantics. TIR retains its own index and weights. | Few lines in the sink; one temporary pair instead of two. Removes 650 launches per matched trace. Standalone original-budget B_SPH was slower in its single replay. | CONDITIONAL |
| B | Corrected device path matches discrete boundary addressing on all tested real and constructed exits. Reads each new position, direction and primitive. | Independent savings are strongest on multi-face fixtures. Dense row-wise gathers trade per-face compact allocations for fixed-shape tensors and a small object-local table. An adapter must supply supported primitive parameterization and tangent metadata. | RETAIN |
| C | Reproduces current backend hits, visibility, receiver addresses and selected RGB. The binding consumes current pose and emitter positions. | Receiver quantization is cheaper; bound-emitter reuse has mixed isolated flight latency. A small table holds receiver dimensions and offsets. Existing first-hit solver stays replaceable. | RETAIN for receiver addressing |
| D | The checked original normals, ordered exits, RNG and ledger are exact on each original fixture. Its current-geometry descriptors supply the normal inputs. | One local NVRTC kernel, historical Torch normalization and measured warm savings. Process compilation and dependency on the local CUDA toolkit add implementation and deployment cost. The demonstrated compiled path uses CUDA on Windows. | CONDITIONAL |
| AB / ABC | Corrected B and C compose with the same A payload and path ownership. The immutable binding is scoped to a current scene revision. | B_SPH full times 51.474 and 48.260 s. ABC removes the repeated receiver quantization work. These arms avoid the D toolchain. | RETAIN as cumulative controls |
| ABCD | Preserves actual edit outputs and both original historical witnesses within their respective equivalence comparisons. | The strongest cumulative arm in the measured matrix. Complete-update displacement is smaller than the compact cost reductions. No writable shared transport state is added. | CONDITIONAL pending owner decision and broader deployment evidence |

| Verdict | Status | Boundary of the finding |
|---|---|---|
| V1 Receiver payload reuse | SUPPORTED | Exact selected address and weight reuse and traced reduction. End-to-end utility alone varies. |
| V2 Boundary-address correctness | SUPPORTED | Exact after preserving original scalar arithmetic on sampled and constructed seams. |
| V3 Boundary-address economics | SUPPORTED | Lower isolated warm boundary latency in the three captured fixtures. |
| V4 Exterior-flight economics | NOT_SUPPORTED | Isolated flight timing has mixed small changes with the same first-hit solver. |
| V5 Receiver-address economics | SUPPORTED | One coordinate quantization per row and table-based receiver addressing. |
| V6 Dynamic materialization | SUPPORTED | Removes original repeated and per-face temporary operations in qualified sinks. Torch peak depends on retained maps and actual fixture size. |
| V7 Host synchronization reduction | SUPPORTED | Eliminates addressed face reads and repeated mask materialization. Remaining dynamic receiver and continuation dependencies persist. |
| V8 Bounded compilation utility | CONDITIONALLY_SUPPORTED | Local normal-input kernel with exact parity and warm elapsed improvement. Cold/module costs and toolchain matter. |
| V9 Cross-geometry applicability | SUPPORTED | Same mechanism on three admitted descriptor families. Rough address and RNG parity checked on one historical fixture. |
| V10 Dynamic and revision correctness | SUPPORTED | Fresh E2_MOV binding/entries and explicit moved-query, changed-emitter and stale-binding tests. |
| V11 Production composition economics | SUPPORTED | Actual matched production-sized batches. Gains vary by fixture and at higher GPU work. |
| V12 Complete update economics | SUPPORTED | Measured original-budget static, rigid and absorptive updates. Each full comparison is a single replay. |
| V13 Memory and lifecycle trade-off | CONDITIONALLY_SUPPORTED | Small measured descriptor residency, explicit construction, original warm basis semantics. Driver code residency is unresolved. |
| V14 Concentrated information preservation | SUPPORTED | All held S128 and L132 halves equal retained output pixelwise. S128 standalone statistics remain below qualification minimum. |
| V15 Cumulative optical fidelity | SUPPORTED | Discrete sinks, original ledger and RNG, current edits and paired historical output under the tested matrix. |
| V16 Future carrier transferability | CONDITIONALLY_SUPPORTED | Query semantics and carrier storage separated by metadata. Future carrier integration remains untested. |
| V17 Next decision readiness | CONDITIONALLY_SUPPORTED | Measured general sink reductions and actual remaining geometry / network compute identify a bounded frontier. Integrated CoFLO economics remain unmeasured. |

Multi-cell triangular parameterizations, arbitrary mesh domains, an in-place geometry mutation API and a future local-space carrier have no qualification from this study. The optimized candidate leaves the existing scene-level HIGH, representation and renderer policies in place. The present evidence supports execution work within the current representation. It provides no justification for reducing optical information. Production adoption and any successor remain owner decisions.

## Reproduction

Repository protocol freeze `9a764436`, A `662d38f9`, first B `a24dee86`, B arithmetic correction `ed5deb2d`, C `c0e8b7a7`, original-budget freeze `c7d6e7ab`, bounded D `76de632a`, cumulative selection `2e4db73c`. Baseline `2986e172` and the preceding WL133A/134/134A records are retained. The learned smooth checkpoint SHA-256 and source admission contract are in `protocol.json`. The serialized BOUNCE source comes from WL134A `results/diag134a/primary/bounce_atoms.pt` and is fingerprinted in the raw reports. FIX streams retain their historical source seeds.

Run from the repository root using the legacy Windows Python 3.11.9, Torch 2.8.0+cu128, CUDA 12.8 and RTX 5080 with driver 610.88. D uses the already installed CUDA 12.8 NVRTC and compiles one local kernel with fused multiply-add disabled. Nsight Systems 2026.1.3 captures CUDA and NVTX. The harness records the exact child commands, synchronized outer timing boundaries, GPU clocks, desktop gate and sampled foreign contexts. The validation uses the completed WL134 and WL134A historical artifacts.

```powershell
$env:D01_LOOP_RECORD = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
$tools134b = 'experiments/ecro_exec134b'
$out134b = 'results/exec134b/primary'
& $py "$tools134b/run.py" $out134b audit audit.py "$out134b/stage_b_corrected_audit.json"
& $py "$tools134b/run.py" $out134b contracts contracts.py "$out134b/stage_c_contracts.json"
& $py "$tools134b/run.py" $out134b compiled compile_check.py "$out134b/stage_d.json"
& $py "$tools134b/run.py" $out134b compact bench.py compact "$out134b/compact.json" O0 A B C AB ABC ABCD
& $py "$tools134b/run.py" $out134b full_static bench.py update "$out134b/full" O0 A AB ABC ABCD --scene B_SPH
& $py "$tools134b/run.py" $out134b full_move bench.py update "$out134b/full" O0 ABCD --scene E2_MOV
& $py "$tools134b/run.py" $out134b full_absorption bench.py update "$out134b/full" O0 ABCD --scene E4_TSPH2
& $py "$tools134b/run.py" $out134b held_s128 held.py "$out134b/held" ABCD S128
& $py "$tools134b/run.py" $out134b held_l132 held.py "$out134b/held" ABCD L132
& $py "$tools134b/run.py" $out134b mixed held.py "$out134b/held" ABCD E3_MIX
& $py "$tools134b/profile134b.py" capture $out134b final all O0 A ABC ABCD
& $py 'experiments/ecro_diag134a/analyze.py' $out134b
& $py "$tools134b/verify.py" $out134b 'evaluation/134B/metrics.json' --final ABCD
& $py "$tools134b/package.py" $out134b 'evaluation/134B'
```

Reproduction of the sequence also uses independent `bench.py development` with `O0 A`, `O0 A B AB`, and `O0 C AB ABC`, writing `stage_a.json`, `stage_b.json` and `stage_c.json`. The first B seam output predates `ed5deb2d`. `profile134b.py capture … stage_c all O0 A ABC` produces the development trace preceding D. The E3 report records the later warm edit-to-frame measurement command and runner hash. The full and held raw maps, frames, energy ledgers and captures remain in `results/exec134b/primary`.

The reviewer package includes the [HTML](../../evaluation/134B/index.html), [same-HTML rendered PDF](../../evaluation/134B/index.pdf), [numeric evidence](../../evaluation/134B/metrics.json) and [manifest](../../evaluation/134B/manifest.json). The 11 landscape pages were rasterized and visually checked. The manifest binds the reviewer artifacts to the raw reports, frame files and trace hashes.
