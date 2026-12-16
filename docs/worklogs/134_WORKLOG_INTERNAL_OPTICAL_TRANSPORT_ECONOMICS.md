# Worklog 134 — Internal optical transport economics

## 2026-12-16 · Scope and Stage 0 freeze

WL134 is a regular batch because the brief authorizes alternative intrinsic optical mechanisms. The latest existing worklog was WL133A. The checkout was 6631830b on ecro_lr3_adapter. The local remote is named kn99e39/NeuralShaderDemo. The checked-out worklog history, retained implementation and provenance match the requested source. WL132 work and pre-existing files belong to the concurrent session.

The baseline uses the original WL130 64-order forward map composition, the WL130A camera excursion with its separate original importance policy, the WL133A deterministic smooth-camera response reuse and the WL133A full RGB basis at eligible fixed-support edits. The retained response file is the WL130 seed-13001 smooth checkpoint. Stage 0 times the original map loop per order on the first historical-sized batch of each source family, separately from matched full-map and complete-frame measurements. The complete rigid update rebuilds the exterior receiver maps. The WL133A rigid audit established that local entries change even when the sphere and material remain fixed.

The baseline replay and mechanism selection are recorded in experiments/ecro_opt134/protocol.json. S128 and L132 are the prospective historical witnesses. Held entry samples, the rigid edit, absorption and stochastic/TIR controls are independent of development. Fidelity is measured throughout without gating progression to independent mechanisms.

Stage 0 at af26d008 passed. The E1_COL and E2_MOV maps reproduced their historical arrays bitwise. The retained B_SPH V1 learned camera excursion took 1.045 s and the complete frame 3.000 s. The E1_COL unit-RGB basis took 47.445 s to build and the warm complete update took 3.219 s. The rigid E2_MOV complete update took 51.363 s. In the first historical FIX and BOUNCE production batches, all 103,793 and 205,985 rows respectively remained active through 64 orders. Separate CUDA order markers measured 670.4 and 878.3 ms over the loops. The detailed order arrays, original ledger, allocator data and source identity are in results/opt134/primary/zero/baseline.json.

### Stage D execution correction

The first launch at 32b966e9 exited before constructing the mapping. The WL133A helper import had added its own functional.py earlier on the import path. The WL134 module was renamed functional_sphere.py. The candidate, knots, source seeds, acceptance policy and intended measurements are unchanged. The corrected launch uses a fresh output directory.

## Independently measured mechanisms

### A · Exact active-state execution

The smooth forward path removes only exactly non-contributing or invalid continuation rows and preserves the ordered sink and physical ledger. The existing rough branch handles its original random stream. In production-sized B_SPH BOUNCE, the all-active timing changed 826.42 → 816.70 ms. The paired zero-flux injection improved 827.43 → 682.99 ms. The prism changed 1,061.31 → 1,048.89 ms. The rough sample preserved RNG state, comparing 994.87 → 999.40 ms. Receiver maps passed numerical equivalence for all four controls. The clear-sphere measurement gives little compaction headroom even though exactly inactive rows are removable. The camera excursion already compacts on its historical importance criterion.

### B · Adaptive residual budget

For each atom and RGB channel the candidate can stop only when its current continuation throughput is at most the declared fraction of that channel's original incident flux. This uses nonnegative energy, passivity of the boundary split and Beer attenuation bounded by one. The future outgoing radiometric mass is bounded by the discarded continuation times (1 + 4 × 2⁻²⁴)⁶⁴. The conservative slack covers the FP32 decode and smaller FP64 path operations. It does not assume a contraction below one, including under TIR. The bound covers all physical exit mass or any sum of nonnegative receiver bins. The TIR tag is reported separately because it duplicates a subset of physical exit mass. The bound is an absolute radiometric bound. Local relative caustic error and camera radiance depend on the receiver's weighting and must be measured.

| Production batch | Baseline at 1e-4 control | OB at 1e-4 | OB at 1e-3 |
|---|---:|---:|---:|
| B_SPH BOUNCE | 830.35 ms | 503.51 ms | 498.16 ms |
| A_PRISM FIX | 1,062.83 ms | 135.02 ms | 134.11 ms |
| E4_TSPH2 BOUNCE with zero green | 827.19 ms | 277.17 ms | 186.08 ms |

All six controls obeyed the bound on both total exit loss and physical receiver-bin L1. Per-order pruning counts and remaining energy are in results/opt134/primary/b/b.json. A fixed five-order cut is recorded separately. The more conservative 1e-4 arm is the independently frozen full-scene candidate. The camera-side importance policy stays separate from the forward-map bound.

At 1e-4, the last processed order was 64 on the clear sphere, 8 in the measured prism and 33 in the absorptive sphere. The prism comparison includes TIR-tagged transport and uses the actual RGB throughput rather than a uniform contraction. In the B_SPH batch the measured receiver-map relative L1 was 4.94e-5 for the 1e-4 policy versus 8.75e-4 for the fixed five-order diagnostic. Several clear-sphere entries still required high orders.

### C · Compiled sphere operator

The centered sphere preserves incident cosine, chord length, and the plane of incidence at each smooth interior reflection. The current query establishes that plane and its first chord. The operator evaluates the frozen learned exterior and interior coefficients at the current entry, then reconstructs each exit using an object-local rotation recurrence and the original branch labels. For interior cosine c and tangent magnitude s, the recurrence uses cos Δ = 1 − 2c² and sin Δ = 2cs. It repeats the original attenuation and nonnegative continuation accounting through the finite order limit. Finite-root and critical-angle decision surfaces have a direct fallback. This gives an analytically equivalent finite sphere operator in exact arithmetic. The implemented float result was tested separately.

B_SPH BOUNCE took 828.84 → 355.67 ms with receiver relative L1 1.12e-17. E2_MOV took 828.99 → 353.40 ms using the same intrinsic operator and fresh entry rays. In the held moved queries the maximum measured exit-position difference was 5.51e-14 m and direction L2 1.69e-13. The absorptive medium required new intrinsic binding and passed the measured correspondence checks. The B_SPH V0 camera excursion with preserved camera-side importance and adjoint branch weights took 1,031.90 → 680.10 ms. Its tagged output differed by 8.10e-17 relative L1. Both forward and adjoint reuse are sphere-specific. No symmetry argument extends this operator to the lens or prism.

### D · Functional entry-to-exit profile

The fitted state interpolates normalized order-resolved exit, absorption, masking and trapped weights on 1,025 knots in the square root of exterior incidence cosine. Its targets are generated in the isolated sphere using the frozen learned splitter, with no scene-image fitting. It reconstructs every outlet position and direction from the current query using the analytic circle, so no mean exit replaces separated optical branches. The profile occupies 4,764,200 bytes per medium and frozen response. B_SPH BOUNCE took 830.19 → 339.76 ms with receiver relative L1 1.79e-6; held exit-flux relative L1 was 1.50e-6. The same table on the rigid edit took 341.48 ms and yielded held exit-flux relative L1 1.45e-6. The distinct absorptive profile yielded 1.75e-6 on held exit flux. These are measured approximations, so the historical focal/caustic comparisons determine the final fidelity interpretation.

## Final holdout freeze

Commit 34cd8e9e fixes the full-budget matrix and two-half historical witnesses. The evaluation covers independent O0, OA, OB, OC and OD and one combined OCB arm. S128 uses both historical map and camera halves. L132 evaluates the full matched FIX family with OB and the historical camera path. Applying the sphere specialization to L132 is deferred because its capped/rimmed domain lacks the constant-incidence circle symmetry. The camera preserves its existing importance policy in all full-frame tests.

### Full-budget update measurements

These are synchronized single replays on the original sample budget. The Stage A–D batch timings and Stage C camera tests provide repeated local timing controls. E2_MOV O0 uses the fresh authenticated Stage 0 replay.

| Arm | B_SPH receiver maps | B_SPH complete update | E2_MOV complete update | B_SPH optical HIGH relative L1 vs O0 | B_SPH Torch map construction peak |
|---|---:|---:|---:|---:|---:|
| O0 | 47.786 s | 50.905 s | 51.363 s | Reference | 569.3 MB |
| OA | 46.847 s | 50.034 s | — | 6.18e-17 | 554.6 MB |
| OB, 1e-4 | 33.151 s | 36.476 s | 36.288 s | 1.58e-5 | 558.1 MB |
| OC | 28.539 s | 31.320 s | 30.169 s | 6.03e-16 | 547.2 MB |
| OD | 27.844 s | 30.872 s | 30.100 s | 1.76e-7 | 551.3 MB |
| OCB | 31.026 s | 33.695 s | 33.546 s | 1.58e-5 | 551.7 MB |

Under the rigid move, OC's optical HIGH and RAW relative L1 were 1.23e-16 and 2.92e-18. OD measured 2.05e-7 and 4.86e-9. OB and OCB both measured about 1.30e-5 on optical HIGH and 3.09e-7 on RAW. The complete frame alone would greatly understate the optical differences. The same intrinsic sphere binding applies to both placements. The exterior atoms, geometric visibility and receiver maps are evaluated again from the current placement. In these single replays OCB took longer than OC even though it discards continuation mass.

The zero-green absorptive E4_TSPH2 frame took 50.646 s with O0, 30.603 s with OC and 19.593 s with OCB. The two alternatives gave optical HIGH relative L1 of 2.95e-16 and 7.79e-6 respectively. The benefit of combining compilation and adaptive termination is therefore workload-dependent. The E3_MIX run combined OC with the retained two-emitter RGB basis. Basis construction took 58.925 s and retained 566,237,760 bytes. Recomposition took 33.17 ms and its frame took 3.097 s. The independent source mixture matched its combined maps bitwise, and those maps matched archived O0 to at most 4.65e-16 relative L1.

### Held-witness execution correction

The interrupted session left the complete full-budget matrix and an empty witness directory. The first resumed witness launch computed the initial S128 arm but exited while assembling its comparison because the comparison helper was missing from the runner's imports. The run log is preserved at results/opt134/historical-resume.log. The import was corrected before fresh confirmation. Candidate code, historical seeds and metrics were unchanged.

The supplemental profiler's first idle check was stopped while it was still waiting, so the required historical fidelity run could take priority. The resumed launches record their contention checks. A desktop-only utilization excursion can coexist with the fidelity check when the detector reports no foreign compute process. Any such late timing stays separate from the primary economic comparisons at the earlier freeze.

### S128 floor-caustic witness

The two original independent halves used 4,194,304 input samples and 64 camera spp each. Over the 2,668-pixel WL130B ROI, OA and OC matched the O0 mean RGB image exactly. OD changed paired relative L1 by 6.07e-7. OB and OCB changed it by 5.43e-6. The peak ratio to R0 was 1.00977 and centroid displacement about 0.702 mm across these controls. The two-half debiased L2 was 0 for O0 and every candidate, with standard error about 0.00913. The frozen one-workload effective block count was 17.01, below the historical minimum of 20, so those standalone verdicts are NOT_EVALUABLE. The original pooled sphere verdict used 32.27 effective blocks and remains preserved. The exact paired check on this holdout directly establishes preservation of the tested caustic signal.

## Reproduction

Run the following from the repository root using the legacy CUDA 12.8 environment used by WL133A. Run GPU commands serially and avoid foreign compute work. The raw outputs record checkpoint identity, seeds, held layouts, memory and measurements. A per-order marker pass is separate from synchronized update timing.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:D01_LOOP_RECORD = '0'
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
& $py -u experiments/ecro_opt134/baseline.py results/opt134/primary/zero
& $py -u experiments/ecro_opt134/batch.py a results/opt134/primary/a
& $py -u experiments/ecro_opt134/batch.py b results/opt134/primary/b
& $py -u experiments/ecro_opt134/batch.py c results/opt134/primary/c
& $py -u experiments/ecro_opt134/batch.py d results/opt134/primary/d_confirm
& $py -u experiments/ecro_opt134/evaluate.py results/opt134/primary/full
& $py -u experiments/ecro_opt134/historical.py results/opt134/primary/historical
& $py -u experiments/ecro_opt134/profile.py results/opt134/primary/profile.json
& $py -u experiments/ecro_opt134/verify.py results/opt134/primary
& $py -u experiments/ecro_opt134/package.py results/opt134/primary evaluation/134
```

The frozen configuration and evaluation matrix are at experiments/ecro_opt134/protocol.json and experiments/ecro_opt134/held_protocol.json. The original WL130 C2_SMOOTH seed-13001 checkpoint is identified by SHA-256 a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c. The package manifest links its HTML, rendered PDF, figures and numeric evidence.

## Final fidelity and architecture review

The completed L132 replay used both original halves with 4,194,304 source samples and 64 camera spp each. The 34,299-pixel through-focal ROI combines lens-first FIX with the separate room-first FIX term. The historical native scalar control had debiased L2 0.68757 and was INADEQUATE. O0 and OB both had debiased L2 0.00000 after the historical noise correction and were ADEQUATE with 541.36 effective blocks. The standard errors were 0.002245 and 0.002246 respectively. OB's paired ROI relative L1 versus O0 was 7.01e-6. Its energy ratio to R0 was 0.99833, the robust peak ratio 0.97476 and the centroid displacement 0.0451 mm. Thus the lens approximation preserves the concentrated signal at the historical detectability threshold, with a small measured paired difference. The compiled and functional sphere candidates have no lens implementation.

S128's OC output agreed pixelwise with the retained archived array in **each** of its two halves. The other measured S128 differences and the standalone effective-block limitation are recorded above. The original pooling of S128 with S129 provides the historical qualification. WL134 chose the smaller S128/L132 witness set prospectively. Adoption beyond these witnessed cases remains open.

The late historical labelling check ran with no foreign compute processes and up to 9% desktop utilization at its start gate. Its map and camera timings are observational. The primary update comparisons come from the earlier full-budget matrix and authenticated Stage 0. The independent numerical verifier matched both O0 B_SPH maps bitwise to WL130A, preserved the rough RNG stream, verified the adaptive balance, confirmed the moved-domain binding and absorption invalidation, and checked the exact zero green channel. The maximum non-adaptive full-map energy-ledger closure error was 5.47e-16. The largest reconciled adaptive absolute RGB ledger imbalance in the measured full scene arms was 4.87e-16.

The supplemental B_SPH BOUNCE profiler completed for all six arms. At 16,384 rows it counted 44,965 CUDA launches for O0, 32,712 for OC and 32,406 for OD. The separate four-repeat wall-time medians for O0 at 2,048 / 16,384 / 205,985 rows were 692.7 / 733.7 / 1,213.5 ms, versus 603.8 / 614.5 / 632.7 ms for OC. The launch count and weak small-batch scaling indicate substantial dispatch and synchronization work remains in this Python/Torch implementation. These are diagnostic profiles with no foreign compute process and up to 31% desktop utilization at the start gate. The primary timing and final speedup claims use the earlier controlled runs.

| Candidate | Fidelity and reuse | Economics and memory | Adoption readiness |
|---|---|---|---|
| OA | Exact row semantics. Retains the original stochastic rough branch and RNG stream. | All-active B_SPH gains were small. Zero-flux control was 1.21× faster. Queue scratch is transient. | Useful exact mechanism when many lanes become inactive. Clear-sphere results provide little reason to select it as the main optimization. |
| OB | Bounded outgoing mass. Measurable optical residuals. The L132 approximation remains historically adequate. | Less forward work on sphere, prism and the absorptive sample. At full B_SPH, 36.476 s versus 50.905 s. Per-row budget state is transient. | A prospective error-budget alternative. The bound and localized residual criterion both matter for any adoption. |
| OC | Mathematically equivalent finite smooth-sphere operator. Measured numerical equivalence on the sphere with new entries and preserved S128 output. | B_SPH 1.63×, rigid update 1.70× and repeated V0 learned camera excursion 1.52×. Intrinsic geometry constants are 32 bytes apart from the existing checkpoint and transient query tensors. | Strongest measured fidelity/economics choice for an isolated smooth sphere. General transport adoption remains a separate decision. |
| OD | Single-medium fitted weight profile with continuous analytic correspondence. Held exit-weight errors around 1e-6. | 4.76 MB per profile. Cold target generation 107.18 ms and packing 0.072 ms on B_SPH. The single complete B_SPH update was 0.45 s faster than OC. | Measurable approximation with no demonstrated decisive execution benefit over OC. No claim for general shapes. |
| OCB | Same sphere reuse as OC with the measured OB contribution loss. | Slower than OC on clear static and moved spheres. Faster on the absorbing E4 workload, 19.593 s versus 30.603 s with OC. Same 32-byte intrinsic constants with additional transient budget state. | Conditional experimental option for attenuation-heavy work. Its localized error maps matter for the adoption decision. |

OC changes the binding cost from repeatedly evaluating the internal learned response and intersections to reconstructing the continuous exits and accumulating them into the exterior receiver maps. On the measured B_SPH camera path learned response rows fell from 6,008,702 to 1,166,444. The rigid-edit gain measures actual current entries and exterior maps. A compatible fixed-support cache still avoids rebuilding those maps on an eligible colour-only edit. There is no measured scene-level CoFLO speedup or general lens, rough-interface or mesh-domain compiled operator. The current measurements support exploiting exact sphere symmetry first where the domain meets the contract. They do not establish the need for a wider fitted representation.

| Verdict | Result | Evidence boundary |
|---|---|---|
| V1 Exact active-state economics | CONDITIONALLY_SUPPORTED | Preserves transport and improves sparsified batches. Limited savings with all-active rows. |
| V2 Adaptive optical economics | CONDITIONALLY_SUPPORTED | Forward-map speedups and a scene-dependent combined arm. Optical approximation recorded. |
| V3 Residual-bound validity | SUPPORTED | Per-input positive radiometric exit bound with finite-precision slack. Local relative focal error remains a separate metric. |
| V4 Compiled operator utility | SUPPORTED | Smooth sphere with unchanged intrinsic geometry and frozen response. |
| V5 Functional mapping utility | CONDITIONALLY_SUPPORTED | Approximate smooth-sphere weights generalize to measured entries, with modest timing difference versus OC. |
| V6 Held entry-query generalization | SUPPORTED | Actual held fixture entries and changed rigid-placement entries on the smooth sphere. |
| V7 Rigid-edit intrinsic reuse | SUPPORTED | Same intrinsic binding, freshly computed exterior geometry and maps after the measured move. |
| V8 Camera-side economics | SUPPORTED | Measured repeated B_SPH V0 learned excursion. Historical camera importance unchanged. |
| V9 Receiver-map economics | SUPPORTED | Measured original-budget B_SPH and E2_MOV rebuilds, with absorption controls. |
| V10 Memory and amortization | CONDITIONALLY_SUPPORTED | Low geometry-constant cost for OC. The D table and E3 source basis have distinct residency and cold costs. Scene-wide scaling remains open. |
| V11 Concentrated information | CONDITIONALLY_SUPPORTED | Exact paired S128 for OC, historically adequate L132 for OB. S128 alone is below the frozen effective-block minimum. |
| V12 RGB, absorption and TIR | CONDITIONALLY_SUPPORTED | Zero RGB channel and Beer attenuation checks, prism TIR-bound evidence, rough RNG fallback. General rough optimization untested. |
| V13 Cumulative optical fidelity | CONDITIONALLY_SUPPORTED | OC preserves the evaluated sphere output numerically. OB, OD and OCB introduce measured differences. |
| V14 Cumulative optical economics | CONDITIONALLY_SUPPORTED | Clear-sphere and moved-sphere speedups are measured on the tested local workload. The best hybrid depends on material and queue occupancy. |

The WL134 reviewer package includes the [HTML report](../../evaluation/134/index.html), [rendered PDF](../../evaluation/134/index.pdf), [numeric evidence](../../evaluation/134/metrics.json) and [manifest](../../evaluation/134/manifest.json). This closes the authorized mechanism study. Candidate adoption remains an owner decision.
