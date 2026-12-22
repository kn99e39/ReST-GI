# WL139 Canonical CoFLO framework

## Stage 1 protocol freeze

The source is the amended WL130B execution at 05e59d720750dabac365d19f79c96d484d5a36da, with the frozen implementation dependencies declared in the original protocol. The entry root package commit is 7f7217ba6f6ad65686e71bdf2091d20b1c4a86bd. The Stage 1 completion gate requires original-versus-canonical behavior on both production-budget workloads in [stage1.json](../../experiments/coflo139/stage1.json). The frozen comparison is an extraction check.

| Target | Original source path | Canonical destination |
| --- | --- | --- |
| Local convex bounds and rigid frames | WL128 optics, WL121 geometry | geometry/convex.py |
| Boundary patch addresses, local frames and quadrature | WL128 ports | geometry/ports.py |
| Lens derivative fixture constraints and sampling | WL130B geom130b | experiments/coflo139/lens_fixture.py |
| Room planes, receiver UV, exterior flight and camera intersection | WL121 geom121, WL130A scene130a | geometry/optical_room.py |
| Emitter cone, BOUNCE gather and Lambert room radiance | WL121 geom121, WL130A scene130a, WL130 couple130 | lighting/optical.py |
| Intrinsic response, weights and interface-only training | WL130 response130, stage130 and learn130 | materials/dielectric.py and materials/boundary_training.py |
| Internal propagation and per-order flux ledger | WL130 compose130 | transport/dielectric.py and transport/ledger.py |
| Exterior deposition, irradiance handoff and solve | WL128 scene128, WL130 compose130 and eval130, WL130B stack130b | transport/receivers.py and transport/optical_room.py |
| Pinhole rays, OPT1/OPT2 and through-dielectric readout | WL128 render128, WL130A camopt130a, WL130B stack130b | rendering/optical_room.py and rendering/dielectric.py |

The canonical runtime graph is fixture configuration → optical room → source atoms and optional room radiance → learned boundary response and internal optical coupling → exit atoms and exterior coupling → receiver maps → separate camera readout. R0 alone uses the historical B0 oracle and evaluation dependencies. R1 runs B4 and both C2 arms in the canonical package. No oracle code, native historical renderer or workflow wrapper is a canonical runtime dependency. Lens-specific dimensions and original scene configuration stay with the fixture adapter.

Selected S128 and L132 are the first final-evidence workloads listed for their respective shapes in the WL130B worklog. Each run uses the frozen original seed formula and recorded camera, two 4,194,304-sample map halves, 262,144-sample map batches, 64 room samples per cell where applicable, 256 by 256 output and 64 camera samples per half. Lens camera continuation uses the amended four-sample chunks. The full run compares all saved receiver maps, ledgers and rendered arrays. The primary intermediate audit checks every incident record in the first 262,144-sample batch and up to 1,024 evenly spaced records per response or exit event. Parameters, indices and deterministic ray and response values must match exactly. BOUNCE flux can inherit the room reduction tolerance. The predeclared floating-point bounds cover the documented accumulation-order effects and the final float32 rounding of maps and camera output. Large differences, nonfinite final arrays or missing evidence fail the gate.

The canonical low-budget runs on both fixtures were development execution checks. They are excluded from the Stage 1 verdict.

## Stage 1 evidence and decision

The extraction and comparison protocol were committed before production execution at a95880c9768fa52518045c426f59325803c3a698. Protocol SHA-256 is 868291b1d85f03c31fc9e99f653af50e0e303d71344ff606bcc90a9cfaa6f69b. The historical freeze, Amendment 2, baseline checkpoint checksums, exact camera poses, scene/light inputs and seeds are in [stage1.json](../../experiments/coflo139/stage1.json). The original protocol plus both amendments matched all 43 declared source file hashes and both historical configuration/assets hashes. The test harness records revisions and CUDA/Python versions for both arms and checks that the canonical execution loads zero historical experiment modules. Both checkpoints loaded without conversion and all 9,858 values per network matched exactly.

| Fixture | Frozen comparisons | Exactly equal comparisons | End-to-end render | Verdict |
| --- | ---: | ---: | --- | --- |
| S128 BOUNCE | 64 / 70 | 55 / 70 | All 16 saved camera fields bitwise equal | PARTIALLY_SUPPORTED |
| L132 FIX | 84 / 84 | 82 / 84 | All 18 saved camera fields bitwise equal | SUPPORTED |

The BOUNCE first batch preserved all 205,362 admitted incident records under the frozen criteria. All 125,428 FIX incident records compared exactly. Sampled boundary responses, exit geometry, TIR masks, order and exit throughput matched their frozen checks across 65 response and 65 exit events per arm. The largest first-batch ledger differences were 6.94e-18 on S128 and zero on L132. All saved receiver maps, including family, order and port histograms, passed. The learned arms were bitwise identical in both fixtures. The L132 B4 family map differed in three values, with maximum absolute difference 1.42e-14.

The six S128 failures are the scalar and per-channel normalized energy closure residuals for each of the three matched arms. The largest candidate-versus-original closure difference was 1.759e-16. Both implementations' maximum per-channel closure residual was approximately 3.88e-16. The closure residual subtracts nearly equal energy sums and the frozen comparator used the small residual itself as the absolute-tolerance scale. Applying that same rule to the archived original and the fresh original replay failed the same six S128 comparisons with maximum difference 1.759e-16, while all archived and replayed S128 irradiance and camera fields matched exactly. Amendment 2 changed lens camera chunking; it did not alter the sphere map calculation. The archived and replayed L132 maps, ledgers and camera fields all matched exactly. This diagnostic localizes the S128 gate failure to the numerical criterion at FP64 roundoff. It does not alter the frozen gate or the recorded negative result.

| Scope | Verdict |
| --- | --- |
| Canonical execution independent of experiment implementation | SUPPORTED |
| Boundary checkpoint compatibility | SUPPORTED |
| Framework and historical evaluation separation | SUPPORTED |
| WL130B optical path, state, geometry and camera separation on the two tested workloads | SUPPORTED |
| Full numerical equivalence under the frozen Stage 1 gate | PARTIALLY_SUPPORTED |

Eight package tests passed. In an additional CPU development diagnostic, the prior and extracted training functions produced identical weights and parameter hashes with seed 13001 on both smooth and rough interfaces with 128 training samples, 32 validation samples, eight updates and batch size 16. This diagnostic was an implementation check, outside the production test. No production checkpoint was retrained for equivalence.

The local Windows 26300 and RTX 5080 run used Python 3.11.9, PyTorch 2.8.0+cu128, NumPy 1.26.4 and NVIDIA driver 610.88. Canonical map composition was 88.23 s for S128 and 323.04 s for L132. Receiver-state memory for the three arms was 475,103,232 and 509,607,936 bytes, respectively. Canonical readout took 0.53 s and 89.65 s, with measured PyTorch peak allocated memory of 2,316,915,200 and 5,275,183,616 bytes. Original and canonical timings include different numbers of arms because the original includes the B0 oracle. The recorded durations do not establish a runtime speedup.

[HTML review](../../evaluation/139/stage1.html) · [PDF review](../../evaluation/139/stage1.pdf) · [Measurements](../../evaluation/139/stage1_measurements.json) · [Same-code archive control](../../evaluation/139/stage1_archive_control.json) · [Artifact manifest](../../evaluation/139/manifest.json)

Raw output is in results/coflo139/stage1, with each arm/workload holding its receiver tensors, map/readout arrays and environment records. The run used the following commands with the existing interpreter. The per-arm commands were run in original then canonical order for each workload under a detached Windows supervisor. Preserve the existing evidence directory before making a fresh replay because original tools skip prior output files. The comparison returns code 1 on the frozen S128 failure after writing its JSON.

    $python = './external/8dna26/.venv-cu128/Scripts/python.exe'
    foreach ($wl in 'S128','L132') {
        foreach ($arm in 'original','canonical') {
            & $python -B experiments/coflo139/stage1.py $arm $wl maps
            & $python -B experiments/coflo139/stage1.py $arm $wl readout
        }
    }
    & $python -B experiments/coflo139/intermediate.py
    & $python -B experiments/coflo139/compare.py
    & $python -B experiments/coflo139/archived_control.py
    & $python -B experiments/coflo139/report.py
    & $python -B -m unittest discover -s tests -v

## Stage 2 disposition

NOT_TESTED. The required Stage 1 gate did not pass, so general material training, changed transport-state semantics, heterogeneous composition, area lights, held descriptors and dynamic-edit qualification were not started. The frozen Stage 1 candidate and complete evidence remain available. No generalization capability was adopted.

## Owner decision on the Stage 1 gate (2026-12-20)

The owner classified the six failed S128 closure-residual comparisons as a comparator defect, because the same comparator fails when the archived original is compared with its own replay. The owner directed that this failure be disregarded. On that decision, the root package at the frozen implementation a95880c9768fa52518045c426f59325803c3a698, recorded through 076a62fb, is the canonical framework baseline and Stage 2 may begin. The recorded measurements and the frozen-gate result above are unchanged.

## Stage 2 design record (2026-12-20)

### Owner decisions

- An uncommitted Stage 2 draft from 2026-12-18 was reviewed and discarded. It traced light-side packets with Mitsuba intersections and sampled material responses, and read the camera through k-nearest-neighbour density estimation. Its diffuse response was an identity affine fit. Its glossy masking table was fitted to the closed-form Smith term. Its near-mirror response was defined in `experiments/`, and its SSS kernel was sphere-specific. No representation diagnosis or complete protocol preceded it. The files are kept, unadopted, under `results/coflo139/discarded_stage2_draft/`. They are not evidence.
- Stage 2 includes the learned Global tail of the manuscript formulation (remaining response = explicit Single-flight + learned Global latent, generator conditioned on geometry and material). The owner identified this as the CoFLO structure that the project specifies. The tail is implemented inside `coflo/`. No experiment module or model86 source is imported, and the WL130B-derived state and transport remain the framework backbone.
- Stage 2 compute may run on the local RTX 5080. The whole stage stays on that machine.

### Architecture plan

| Manuscript element | Stage 2 implementation inside `coflo/` |
| --- | --- |
| Incident and outgoing fields e, b (Eq. 1) | Functional state per (patch, direction bin) address with joint within-address spatial and angular content, typed ownership and lifecycle. Final basis chosen after the Phase A diagnosis. |
| Free-space coupling C(G) (Eqs. 9, 13) | Outgoing state sampled into rays, intersected with the current geometry and encoded at receiver addresses |
| Optical-domain composition (Eq. 2) | Existing WL130B interface response and internal coupling, with an atom/state adapter |
| Material descriptor to intrinsic response (Eq. 8) | Common binding from descriptors to family responses. The WL83 ER compiler serves the coated-conductor family. A material-conditioned learned operator maps incident to outgoing state. |
| Nonlocal medium | Object-local entry-to-exit kernel on the medium boundary addresses |
| Remaining response (Eqs. 6, 7, 14, 15) | Explicit Single-flight plus learned Global tail generated from the geometry state and material features. The explicit repeated composition of the same operators is kept as a diagnostic arm. |
| Camera (Eqs. 3, 18) | Physical first scattering at x1 and query of the camera-independent state at x2, with separate EMIT, LOW and HIGH buffers |

Phases: A, representation diagnosis with physical operators; B, framework implementation; C, training; D, frozen confirmatory runs on I1–I6 with reports. Each confirmatory protocol is committed before its runs.

Known limitations, declared before results:

- WL101 materials are defined by ER closures, so there the measurable learned contribution is the functional response and the Global tail. The ER compiler is evaluated against the layered reference only on WL84.
- A fixed-resolution functional state may fail to express near-mirror interreflection. Phase A decides this, and an incapable mechanism stops as a negative result.
- The medium kernel is trained per asset and is reported as a restricted geometry qualification.
- Edits use full state rebuild. Selective recomputation is not implemented.
- Sampled coupling cost scales with the coupling sample count.


## Stage 2 Phase A protocol freeze (2026-12-20)

Phase A measures how much camera-visible information each candidate transport-state representation loses on the WL139 fixtures. Every operator is physical, with no learning. The frozen protocol is `experiments/coflo139/protocol_phase_a.json` and the chain is `experiments/coflo139/run_phase_a.sh`. Output goes to `results/coflo139/phase_a/`.

### Canonical additions

- `coflo/geometry/surfaces.py`: an object-local surface carrier for rectangles, boxes and spheres. Patch identities are fixed at construction. `set_pose` accepts rigid edits only and leaves every patch address unchanged. Directions use the WL130B port bins (nz = 4 uniform in cos θ, nphi = 16).
  - Inside a bin, the coordinates are uniform in projected solid angle. A state that is uniform in these coordinates has uniform radiance, so decoding never divides by cos θ. With solid-angle-uniform coordinates, the decoded radiance (density / cos θ) diverges in the horizon ring.
- `coflo/transport/field.py`: an address state (one RGB value per patch and bin) and a functional state (HatLattice moments per address). Both support encode, radiance decode, total and sampling.
- `tests/test_coflo_surfaces.py`: address/ray round trip, patch areas, rigid-edit invariance, rejection of non-rigid edits, and the field measure (total, Monte Carlo integral of radiance × cos, sampled flux).

The package imports nothing from `experiments/`.

### Experiment harness (`experiments/coflo139/`)

- `fixtures.py`: adapters for the I1, I2, I3 and I4 scenes, built as their original scripts build them:
  - WL84 coat cases through render84 / R81 with the layered `lay81` reference material;
  - WL101 near and SSS tour states through pt100 with the original ER closures and spot light;
  - the WL138 area-light scene exactly as `results/coflo138/quick_edit_4096/render.py` builds it.
- `physical.py`: physical light tracing (emission, coupling, surface response or medium entry-to-exit walk), the exact-state camera splat X, and an event-tagged camera walk.
- `phase_a.py`, `phase_a_reference.py`, `phase_a_score.py`: the Phase A driver, the R0 reference and the scorer. The scorer uses the unchanged `experiments/ecro_d01b/stats_b.py`.

### Development record (seeds 139000 / 139500; not evidence)

- Light tracer, order 1: per-patch incident flux against an NEE patch integral, 32M packets.
  - Totals agree within 0.03 % on area, coat, near and sss.
  - The median per-patch difference is 0.35–0.5 %.
- Event-tagged camera walk against the archived 4096-spp WL138 area-light reference: energy 0.9994, debiased relative L2 −0.004.
- Exact-state splat X against the camera references, per band (n = 1, 2, ≥ 3), 128², 134M packets.
  - Area and sss agree within noise: energy within 0.3 %. For sss this holds on pixels outside the medium.
  - Coat: n1 and n2 agree within noise. At n ≥ 3 a residual of 0.027 ± 0.007 remains (still ADEQUATE), with per-surface sums within 0.5 % on the large surfaces.
  - Near: n1 agrees. At n ≥ 2, X is dominated by variance on the α = 0.01 near-mirror floor r5, where half-noise is 0.93. Light tracing to the camera cannot resolve a near-mirror first hit. For this reason R0 is the primary Phase A control and X is a cross-check.
  - The camera reference itself is heavy-tailed on the caustic receiver r2 at n2: at 16384 spp per half, the two halves still differ by 16 %.
- Defects found and fixed during development:
  - The Mitsuba sensor starts rays on its near-clip plane. A pinhole fitted to those ray origins sat 1 cm forward, which shifted edge pixels by about half a pixel (order-1 energy +2.9 %). The pinhole is now the sensor's `to_world` translation.
  - scene86 marks point lights with `cos_cut = −2`. The spot emitter clamps this to −1. Without the clamp, order-1 power on near was 1793 instead of the NEE value of 1118.
  - Random streams were drawn at a fixed width, which did not match compacted packet arrays and crashed the virtual call. Streams are now drawn per order at the packet width.
  - On this RTX 5080, Dr.Jit 0.4.6 stream compaction (`dr.compress`) hangs above about 16k lanes. Compaction is done in torch.
- `lay81` is a stochastic estimator: `eval` is one random walk and `sample` returns the walk weight with a reported pdf of 1. Its per-call streams are hashed from the query and `R81.PASS_SEED`. I first read eval noise as non-reciprocity, replaced the light-side response with an explicit adjoint (eval/pdf), and got X against R0 at n ≥ 3 of 0.58. That change is withdrawn. The plugin's own sample weight is used, and every launch and camera batch advances `PASS_SEED`, as the original renderers do.
- The first readout design read states only at x1. The manuscript camera (Eq. 18) computes LOW exactly and reads the camera-independent state at x2 through the physical first scattering at x1. B@x2 was added as the primary B readout, and the primary band became n ≥ 3.
- Address states on the area-light near-mirror floor over-predict camera energy at n = 1: E-A 3.9×, B-A 2.3×, falling to 1.26 and 1.09 at F2. The diffuse walls are within 2 % at every resolution. This is representation loss under perspective near-mirror viewing; it is not a code defect.
- Full-scale probe on near: readout of three E states takes 46 s per half (10.5 GB peak); composed B-F2 takes 93 s per half (13.3 GB peak with the 11 GB field budget).

### Frozen design

- Fixtures:
  - area:baseline (depth 16);
  - the three WL84 coat cases (depth 3);
  - near:0 and sss:0 (depth 6).
- Representations:
  - E-A, E-F1 (7, 3), E-F2 (7, 7);
  - B-A, B-F1 (3, 7), B-F2 (5, 11).
- Readouts: E@x1, B@x1 and B@x2. Modes: composed (the representation is applied at every order) and readout (one encode and decode).
- Controls: R0 is the camera reference at 1024 spp per half. X is the exact-state splat.
- Metric and verdict:
  - `stats_b.debiased` with a block bootstrap;
  - three-state verdict at 0.05, where ADEQUATE also needs SE ≤ 0.015, and n_eff ≥ 20.
- Precondition: X against R0 must not be INADEQUATE in any band. A fixture that fails is CONTROL_FAILED.
- Primary rows: composed mode, n ≥ 3, surface ROI, against R0, for E-A/F1/F2@x1 and B-A/F1/F2@x2.
- Findings PA1–PA4 are defined verbatim in the protocol. PA4 gives the default Phase B state by a frozen selection rule. The owner decides the Phase B state.
- Scale: 256², 32 launches × 4,194,304 packets per half, 64 camera spp per half. Seeds: 1391000 for light and readout, 1395000 for R0.

## Stage 2 Phase A results (2026-12-20)

### Run

- Protocol and harness: commit c88ddece, unchanged. The chain `experiments/coflo139/run_phase_a.sh` ran detached on the local RTX 5080 from 05:11:46 to 06:27:39 KST. All 54 steps were OK on the first attempt; no step was retried, failed or stopped.
- Raw outputs: `results/coflo139/phase_a/` (gitignored). Interpreter: `external/8dna26/.venv-cu128`.
- Written after the freeze and before any result was read: `experiments/coflo139/phase_a_summary.py`, which applies PA1–PA4 as worded in the protocol, and `experiments/coflo139/phase_a_report.py`, which builds the reviewer package.
- Written after the results were read: `experiments/coflo139/phase_a_noise_diag.py`, a descriptive diagnostic that sets and changes no verdicts (see below). The report's shared difference scale was also changed after the first build: it was the maximum absolute difference (M = 222, set by isolated reference fireflies, which left every map blank) and is now the 99.5th percentile over all scored state pixels (M = 1.44). Pixels beyond M clip.
- Reviewer package: `evaluation/139/phase_a/` (`index.html`, `index.pdf`, 8 figures, `phase_a_summary.json`, `phase_a_noise_diag.json`, `manifest.json` with sha256).

### Control precondition (X against R0; n1, n2, n ≥ 3)

No fixture is INADEQUATE in any band, so all six fixtures are evaluable.

| Fixture | n1 | n2 | n ≥ 3 |
|---|---|---|---|
| area:baseline | NOT_EVALUABLE | ADEQUATE | ADEQUATE |
| coat iid_1, iid_0, hard_1 | ADEQUATE | ADEQUATE | ADEQUATE |
| near:0 | ADEQUATE | PRECISION_LIMITED | PRECISION_LIMITED |
| sss:0 | ADEQUATE | ADEQUATE | ADEQUATE |

The area n1 cell is NOT_EVALUABLE because its energy sits in few blocks: n_eff is 11.3 of 971 scored blocks, against the threshold of 20. Its eps is 0.000 ± 0.004 and its energy ratio 1.001.

### Primary rows (composed, n ≥ 3, surface ROI, against R0): eps and frozen verdict

| Fixture | E-A@x1 | E-F1@x1 | E-F2@x1 | B-A@x2 | B-F1@x2 | B-F2@x2 |
|---|---|---|---|---|---|---|
| area:baseline | 0.2116 INADEQUATE | 0.1112 INADEQUATE | 0.0558 PRECISION_LIMITED | 0.1439 INADEQUATE | 0.0550 PRECISION_LIMITED | 0.0268 ADEQUATE |
| coat iid_1 | 0.0674 INADEQUATE | 0.0068 ADEQUATE | 0.0000 ADEQUATE | 0.0174 ADEQUATE | 0.0000 ADEQUATE | 0.0000 ADEQUATE |
| coat iid_0 | 0.0656 INADEQUATE | 0.0044 ADEQUATE | 0.0000 ADEQUATE | 0.0236 ADEQUATE | 0.0124 ADEQUATE | 0.0000 ADEQUATE |
| coat hard_1 | 0.1976 INADEQUATE | 0.0402 ADEQUATE | 0.0350 ADEQUATE | 0.1411 INADEQUATE | 0.0752 INADEQUATE | 0.0442 ADEQUATE |
| near:0 | 0.1959 INADEQUATE | 0.0833 INADEQUATE | 0.0360 ADEQUATE | 0.1753 INADEQUATE | 0.0725 INADEQUATE | 0.0000 ADEQUATE |
| sss:0 | 0.0329 ADEQUATE | 0.0075 ADEQUATE | 0.0076 ADEQUATE | 0.0136 ADEQUATE | 0.0069 ADEQUATE | 0.0037 ADEQUATE |

Secondary medium ROI on sss:0 (B@x1, composed, n ≥ 3): B-A 0.0717 INADEQUATE, B-F1 0.0244 ADEQUATE, B-F2 0.0000 ADEQUATE.

### Frozen findings

- **PA1, address-state loss:**
  - LOSS_PRESENT: area:baseline, coat hard_1, near:0.
  - NO_LOSS_SHOWN: coat iid_1, coat iid_0, sss:0.
- **PA2, functional recovery over the address state** (improvement Δ ± SE for F1 / F2; established when Δ ≥ 0.05 and Δ − 1.96 SE > 0):
  - area: E path +0.100 ± 0.011 / +0.156 ± 0.010, B path +0.089 ± 0.008 / +0.117 ± 0.007. All four are established. The smallest adequate functional state is none on the E path and F2 on the B path.
  - coat hard_1: E path +0.158 / +0.163, B path +0.066 / +0.097. All are established. The smallest adequate state is F1 (E) and F2 (B).
  - near: E path +0.113 / +0.160, B path +0.103 / +0.175. All are established. The smallest adequate state is F2 on both paths.
  - coat iid_1 and iid_0: established on the E path (+0.061 to +0.067) and not on the B path (+0.011 to +0.024). The smallest adequate state is F1.
  - sss: not established on either path (+0.007 to +0.025). The smallest adequate state is F1.
- **PA3, compounding (composed minus readout):** NOT_SHOWN for every arm on every fixture. The largest delta is +0.036 ± 0.009 (area B-A@x2).
- **PA4, frozen selection rule:**
  - E@x1: F2 (2,401 moments per address) covers five fixtures. area:baseline is outside as NOT_ESTABLISHED.
  - B@x2: F2 (3,025 moments per address) covers all six fixtures.
  - The default Phase B state by the frozen rule is **B@x2 F2**. The owner decides the Phase B state.

### Post hoc descriptive diagnostic (not frozen; no verdicts)

The functional-state panels show visible texture that the frozen verdicts score as adequate. The most visible case is the sss medium crop at B-F2@x1, which scores eps 0. `phase_a_noise_diag.py` separates, on luminance, the reproducible error against R0 from the half-to-half noise of the arm:

- The texture is mostly estimator noise of the composed state, not bias. For sss B-F2@x1 (medium), the arm's half-mean noise is 0.210 of the reference (R0: 0.041). The correlation of arm − R0 between halves is −0.036, and the debiased error is 0 at both block and pixel resolution. The arm noise rises with resolution: 0.020 (A), 0.086 (F1), 0.210 (F2). On surface ROIs the rise is smaller, from about 0.03 to 0.05–0.08 on area and near.
- The frozen metric debiases against the two halves, so this noise does not count against an arm.
- The frozen metric pools 8×8 blocks. Per-pixel debiased error is larger where bias varies inside a block:
  - area B-F2@x2: block 0.029, pixel 0.068;
  - coat iid F2 arms: block 0, pixel 0.027–0.034;
  - near B-F2@x2: 0 at both.
- The camera reference is heavy-tailed on near:0. The half-mean pixel noise of R0 there is 1.16 of its own level, against 0.03–0.16 on the other fixtures. This is consistent with the PRECISION_LIMITED precondition cells.

### Limitations

- On near:0 the control precondition is PRECISION_LIMITED at n2 and n ≥ 3. The near verdicts rest on a camera reference with a heavy caustic tail; light tracing (X) cannot resolve its α = 0.01 near-mirror first hit.
- The verdicts measure bias only. Phase A does not compare the noise of the representations at a fixed light budget. The higher-resolution functional states are visibly noisier at 2 × 32 × 4,194,304 packets, most strongly on the sss medium readout.
- All operators are physical. Phase A says nothing about how well a learned state reaches the same representation.
- Six fixtures from four scenes, at 256² and one seed pair. The area n1 precondition cell is NOT_EVALUABLE.

### Own assessment (not part of the frozen verdict)

- Loss of the address state is real wherever the higher-order field has angular structure the bins cannot hold: the near-mirror floors of area and near, and the specular hard_1 coat. Moments inside the address recover it, and the gain grows from F1 to F2 on those fixtures.
- Reading the outgoing state at x2, as the manuscript camera does, needs the full B-F2 resolution to be adequate on every fixture. E@x1 at F2 is adequate on five and borderline on area (0.0558, PRECISION_LIMITED).
- With physical operators, repeated composition adds no measurable bias at any resolution. Whether this holds for learned operators is outside Phase A.
- The diagnostic shows a cost the frozen rule does not weigh: the noise of the high-resolution states, which matters most for the medium readout at x1.

## Owner decision on the Phase B state (2026-12-20)

The owner selected **B@x2 F2** as the Phase B transport state:
- the camera-independent remaining outgoing radiance field on the (patch, direction bin) addresses, with (5, 11) hat-lattice moments inside each address (3,025 per address);
- read at the second camera hit x2 through the physical first scattering at x1 (manuscript Eq. 18).

This is the default of the frozen PA4 rule. The costs disclosed before the decision:
- It is the largest candidate, at 1.4 to 3.0 GB per fixture as a float32 RGB state.
- At a fixed light budget it has the highest estimator noise of the candidates.
- The medium readout at x1 is the noisiest readout (half-mean noise 0.21 of the reference on sss).

Two further owner decisions the same day: the WL132A raw data on LabServer69 (`~/rest_glass132a`, 99 GB) was deleted, and WL132 stays closed.

## Stage 2 Phase B implementation plan (2026-12-20)

Everything below is implemented inside `coflo/`. `experiments/coflo139/` keeps only fixture adapters (scene configuration), protocols and evaluation.

### B1. Canonical physical transport machinery

The Phase A mechanisms that the framework itself needs move from `experiments/coflo139/physical.py` into the package. The Phase A harness stays unchanged as frozen evidence.
- **Scene interface.** A documented protocol for geometry (surface carrier and Mitsuba scene), material binding per hit, emitters and camera. Fixture adapters implement it.
- **Source state s_t.** Direct light from point, spot and finite-area emitters is encoded as an incident functional state at the receiver addresses. The incident lattice is (7, 7): Phase A showed E-F2 at (7, 7) to be adequate as the input to a physical response on five of six fixtures, and that is the role of e in b = S[e].
- **Coupling C(G).** An outgoing state is sampled into rays, intersected with the current geometry and encoded at the receiver addresses. This is the sampled coupling declared in the design record.
- **Sampled physical response.** Used for training targets and oracle arms only; it is reference-side computation, not a production response.
- **Camera (Eq. 18).** EMIT, LOW and HIGH sample-mean buffers. LOW is the physical direct scattering at x1 and x2. HIGH is W1 times the queried state at x2. Any field that exposes radiance(patch, bin, q) can be read.
- **Targets.** Camera-independent probes give Y2 (second event) and Yh (third to D−1-th event) as B-F2 states.

### B2. Learned operator (manuscript Eqs. 12–16, 20–22, functional form)

- **Tokens.** Patch geometry (position, normal, tangent, area, open-space fraction) and a material embedding from the material descriptor. Relations are form factors from the coupling rays (Eq. 21). The generator f_θ uses relation messages and scene context (Eq. 22).
- **Factors.**
  - c_p is the encoder from the incident (7, 7) state to a latent.
  - a_p is the decoder from the latent to the B-F2 field. It is evaluated implicitly on the lattice nodes from (token, bin, node).
  - P_p and Q_j are the Global-tail projections.
- **Response.** B̂ = a_p c_p E⁽¹⁾_p (Single-flight, with E⁽¹⁾ obtained by coupling the learned first response a c s) plus a_p P_p Σ_j A_j Q_j u_j (Global). Explicit repeated composition of the same operators is kept as a diagnostic arm.
- **Loss.** Component-wise supervision (Eq. 16) with the normalised error of Eq. 20 on Y2, Yh and their sum.

### B3. Training infrastructure

- Target generation per training configuration.
- Training configurations are rigid poses of the movable objects, disjoint from the evaluated edit poses, so the parameters can stay frozen across the evaluated edits.
- Optimiser and checkpoint format.

Phase C runs the training. Phase D runs the frozen confirmatory protocols on I1–I6.

## Stage 2 Phase B1: canonical physical transport machinery (2026-12-20)

### Added to the package

- `coflo/scene.py`: the scene adapter contract. Experiments implement it; the framework never builds scenes.
- `coflo/physical/`: physical light transport, ported unchanged from the Phase A harness, which stays frozen.
  - `interop`: Dr.Jit / torch exchange, compaction in torch, PCG32 streams.
  - `emission`: packet emission and camera-side next-event estimation for point / spot lights and finite-area emitters.
  - `tracing`: intersection, the physical response, the homogeneous medium walk and light tracing. The physical response and the medium walk are reference-side only.
- `coflo/transport/coupling.py`: state encode / decode, the source projection s_t, and sampled free-space coupling C(G).
- `coflo/rendering/transport_camera.py`: the Eq. 18 camera with EMIT, L1, L2 and H_<field> buffers.
  - First hits on a medium boundary are not read; their camera-side response is the medium kernel, which comes with B2. They are reported in `medium_first`.
  - At x2 on the medium boundary, L2 reads an optional first-response state of the medium.
- `coflo/training/targets.py`: light-side probes for s, q, Y2 and Yh.
- `tests/test_coflo_transport_b1.py`: emitted power in the source state, flux conservation of coupling in a closed box, and the camera direct term against its closed form. These tests and the surface tests pass (6 tests).

No package module imports `experiments/`.

### Development check (seeds 139000 / 139500; not evidence)

The new camera reading physical Y2 + Yh B-F2 targets, at Phase A scale (32 launches × 4,194,304 packets, 64 spp per half, 256²), compared with the Phase A R0 halves on the surface ROI (eps, SE, energy, verdict):

| Fixture | n1 (L1) | n2 (L2) | n ≥ 3 (H) |
|---|---|---|---|
| coat iid_1 (8 launches, 32 spp) | 0.000, 0.000, 1.000, ADEQUATE | 0.025, 0.013, 1.001, ADEQUATE | 0.000, 0.006, 0.999, ADEQUATE |
| area:baseline | 0.021, 0.011, 1.004, NOT_EVALUABLE | 0.055, 0.031, 1.004, PRECISION_LIMITED | 0.025, 0.005, 1.000, ADEQUATE |
| near:0 | 0.001, 0.000, 1.000, ADEQUATE | 0.000, 0.034, 1.115, PRECISION_LIMITED | 0.029, 0.016, 0.999, PRECISION_LIMITED |
| sss:0 | 0.000, 0.000, 1.000, ADEQUATE | 0.046, 0.002, 0.961, ADEQUATE | 0.004, 0.001, 0.999, ADEQUATE |

- The near n2 energy of 1.115 is within the heavy-tail spread of the reference seen in Phase A development.
- The sss n2 deficit of 4 % is the medium first-response term at x2, which this check did not supply.
- One defect was found and fixed during the check: one field serving two target kinds was divided by the launch count twice.

## Stage 2 Phase B2 formulation decisions (2026-12-20)

The owner directed that formulation choices inside the brief be made against the brief's required level rather than presented as options. The choices and their grounds:

1. **Intrinsic response S_θ is a full-rank operator on functional states.** For each material it maps the incident (7, 7) state to the outgoing (5, 11) state at the same surface point. It is compiled from the material's response, as defined in item 4.
   - Grounds: brief I2 (actual learned sharp interreflection), F (the outgoing state is a valid input to further coupling and response) and G (actual state-to-state operator application).
   - The per-patch K-dimensional latent of the manuscript's scalar formulation (Eqs. 12–14, a_p c_p) cannot carry the near-identity directional map of a near-mirror. Any sharp structure that Phase A showed the F2 state can hold would be lost at the response.
2. **Single-flight is explicit composition:** B_single = S_θ C(G) S_θ s. This is T q of Eq. 7, with learned intrinsic responses and physical coupling.
3. **The Global tail generates the senders' remaining field, and one explicit flight follows.**
   - Formula: B_global = S_θ C(G) Ĝ, with Ĝ = S_θ[Ê], Ê_p = D_p(P_p Σ_j A_j Q_j u_j) and u_j = c_j s_j. The latent factors (c, Q, P, D) come from the geometry and material generator f_θ (Eq. 22).
   - This keeps R* = T(q + Ĝ), where Ĝ approximates the remaining field one order shorter (Σ_{k=2}^{D−2} b_k).
   - Grounds: brief I2 asks for sharp interreflection, including the reflections of multiply scattered light. If the latent generated the receivers' field directly, those reflections would be limited to the generator's resolution; with the last flight explicit, the learned responses and the coupling carry them.
   - The learned higher-order contribution stays separately measurable: H is read as separate Single-flight and Global buffers (brief D, and the stop condition on physical fallback).
   - Explicit repeated composition of the same operators stays as the diagnostic arm.
4. **Training separation.**
   - S_θ is trained on intrinsic material data per family, conditioned on the descriptor and evaluated on held descriptors (brief E). It is frozen under edits and compiled to the lattice operator by sampling its response.
   - The generator is trained on camera-independent physical targets with S_θ fixed: Ĝ against Σ_{k=2}^{D−2} b_k, plus Eq. 16-style component losses on the read state.
   - Where a family's descriptor already is a learned closure (the WL101 ER materials), S_θ is that closure, as declared in the design record.
5. **Material groups.** The scene adapter reports a material group and an RGB scale per surface point:
   - textured diffuse albedo scales its family operator;
   - distinct closures are distinct groups.
   - Rotation invariance about the normal is assumed when an operator is compiled per group, and tested against the per-point physical response.
6. **The medium (I3)** is an entry-to-exit operator on the medium boundary addresses, trained per asset. It is reported as a restricted geometry qualification.

## Stage 2 Phase B2a: intrinsic response operators (2026-12-20)

### Added

- `coflo/transport/operator.py`:
  - `AngularCompiler` compiles a group's angular operator K_g [3, 7744, 3136] from (7, 7) incident to (5, 11) outgoing nodes by sampling its light-side response.
  - `SpatialWeights` holds the per-patch spatial weights, including the group indicator and the RGB scale (texture).
  - `apply_response` applies S as deterministic matrix products per group and patch chunk. Negative groups, i.e. medium boundaries, are skipped.
- `coflo/physical/response_sampling.py`: samples a bound response at a fixed surface point, in the carrier frame, with the group scale divided out.
- `coflo/materials/er.py`: the ER closure runtime and the `ERResponse` adapter, ported from the WL83 Dr.Jit runtime. Eval and pdf are identical to the original on 65,536 random pairs per WL84 state (maximum difference 0).
- `experiments/coflo139/scenes_b.py`: the material-group contract on top of the frozen fixture adapters.
- `experiments/coflo139/wl84_learned_states.py`: decodes the frozen WL83 compiler's stored predictions for the WL84 held descriptors into compiled ER states (`results/coflo139/materials/wl84_er_states_s8301.json`).
  - Source: compiler seed 8301, checkpoint sha256 recorded in the WL83 training record.
  - The compiler network weights are not in the local results. The stored held-set predictions are its outputs.
- A Lambert-operator test checks the albedo of every column and the projected-solid-angle uniformity of the output (all tests pass).

### Lobe anisotropy

Rotation invariance about the normal is assumed when an operator is compiled per group. The lobes are close to isotropic:
- WL84 states: au / av differ by at most 0.9 %, 2.0 % and 8.0 %.
- WL101 materials: at most 3.8 %.

### Development check (seeds 139000 / 139500; not evidence)

Operators compiled from the scenes' physical responses (2 representative points per group, 4,096 samples per incident node) were applied to the source state, and compared through the transport camera's H buffer with physical light tracing. Scale: 32 launches × 4,194,304 packets, 64 spp per half. Each cell gives eps, SE, energy and verdict.

| Fixture | q = S s against b_1 | Single-flight S C S s against b_2 |
|---|---|---|
| coat hard_1 | 0.015, 0.002, 1.001, ADEQUATE | 0.020, 0.004, 1.002, ADEQUATE |
| area:baseline | 0.020, 0.003, 0.999, ADEQUATE | 0.027, 0.004, 1.008, ADEQUATE |
| near:0 | 0.081, 0.011, 0.992, INADEQUATE | 0.014, 0.019, 0.998, PRECISION_LIMITED |

On near, q depends on the point light's direct incidence, which is sharp in direction at each position. Passing it through the (7, 7) incident lattice blurs its mirror reflection. The camera computes n = 2 physically, so q enters only as the coupling input, and the Single-flight state built from it agrees within precision.

## Stage 2 Phase B2b formulation decisions: Global generator (2026-12-20)

These choices are made against the brief's required level, as the owner directed for B2.

1. **The generator learns only the part of G that is not already constructed.**
   - Decision 3 defines G = S_θ[Ê] ≈ b_2 + … + b_{D−2}.
   - The Single-flight path already builds the exact first incident state E⁽¹⁾ = C q, and S_θ E⁽¹⁾ = b_2 is the Single-flight state itself.
   - G is therefore built as G = S_θ[E⁽¹⁾ + Ê]. Ê approximates C(b_2 + … + b_{D−3}), and S_θ Ê is trained against Yg = b_3 + … + b_{D−2}.
   - The Global outgoing contribution S C G then splits into:
     - b_3, from explicit composition of the learned responses;
     - S C S Ê, the learned Global contribution, covering b_4 … b_{D−1}.
   - Grounds:
     - Regenerating E⁽¹⁾ through the latent would replace an exact state, which already holds the sharp structure the brief asks for in I2, with a lower-resolution approximation.
     - The cost is unchanged: E⁽¹⁾ is already built, and S and C are applied the same number of times.
   - Consequences:
     - The Global tail is empty for D = 3 (I1; manuscript: "D = 3이면 Global 항은 비어있다").
     - Ê is empty for D = 4.
     - It is non-empty for I2 and I3 (D = 6: b_4, b_5) and for I4 (D = 16: b_4 … b_15).
   - The camera reads Single-flight, explicit b_3 and the learned Global contribution as separate H buffers, so the learned higher-order contribution stays separately measurable (brief D; stop condition on physical fallback).
2. **Factor structure (manuscript Eqs. 12–15 and 21–22, functional form).**
   - The tokens, relations and layers are as in the manuscript and the prior scalar ECRO recipe:
     - patch position, normal, tangent, log area, response features and open-space fraction;
     - Eq. 21 form factors from cosine-distributed state rays;
     - three rounds of Eq. 22 with a 128-wide token.
   - Global latent: rank 24 per channel over 16 sender / receiver channels.
   - The encoder c reads five flux moments per incident bin: total, and the first spatial and angular moments.
   - The decoder writes the (7, 7) incident lattice through 16 shared non-negative node modes. Each mode is a distribution over the 2,401 nodes, with per-(patch, bin) coefficients a_(p, b) z_p.
   - All factors are softplus, so Ê is linear in s, zero for a zero source and non-negative for a non-negative source.
   - A single learned output scale is initialised from the first training record's total flux. Without it, the product of five softplus factors starts 10¹⁶ away from the target scale (development observation).
   - The patch area of Eq. 14 is not applied separately: s is a flux state, so the sender latent already carries the patch area.
3. **The generator's material input is computed from S_θ, not from a material descriptor.**
   - For each patch: per incident zenith ring, the operator's RGB albedo (times the group's RGB scale at the patch centre) and its output-bin concentration.
   - The generator therefore depends on materials only through their learned intrinsic responses.
4. **Training scope.**
   - One generator per fixture case, trained on configurations disjoint from every evaluated configuration and frozen across the evaluated edits.
   - I2 and I3: the original WL100 train split of the case (128 geometries × 4 lightings). The WL101 tour states are the WL100 test rows.
   - I4: the configuration set is fixed when the area material families exist.
   - The geometry frame used for the position features is fixed per case from its first training configuration.
5. **Loss.**
   - Eq. 20 on S_θ Ê against Yg, on random chunks of receiver patches.
   - Normaliser: the target's mean over the patch's bins and nodes, plus 5 % of the field mean (prior scalar ECRO recipe).
   - Optimiser: Adam with warm-up, cosine decay from 10⁻³ to 10⁻⁵ and gradient clip 10 (prior recipe).
   - The component terms of Eq. 16 on the read state are evaluated, not trained. S C is linear and fixed, so a match of G implies a match of Yh up to S C. Training through the sampled coupling would put the coupling's Monte Carlo noise into every gradient.
6. **Targets are generated online.**
   - Each visit to a training configuration builds its record with fresh light-tracing seeds: relations, spatial weights, source moments and the Yg target (32 launches × 4,194,304 packets, about 6 s on the 5080). Nothing is stored, and every visit sees an independent unbiased target estimate.
   - Grounds:
     - A stored float16 target is 1.55 GB per near configuration.
     - Per-node target noise is larger than the signal at small budgets: two independent 4-launch estimates differ by relative L2 1.15, while their per-address totals differ by 0.07. A fixed set of stored targets would carry its noise into the fit.

## Stage 2 Phase B2b: Global generator and training infrastructure (2026-12-20)

### Added

- `coflo/transport/relations.py`: Eq. 21 form factors from cosine-distributed state rays, and the open-space fraction.
- `coflo/transport/generator.py`:
  - `GlobalGenerator`: tokens, Eq. 22 layers, the softplus factors c, Q, P, a, the shared node modes and the output scale (886,977 parameters).
  - `PatchGeometry`: the source-independent inputs.
  - `response_features`: generic descriptors of a compiled operator.
- `coflo/transport/operator.py`: `response_rows`, a differentiable S on a chunk of patches (the same operator as `apply_response`).
- `coflo/transport/compose.py`: the scene-level response.
  - `coflo_response` builds Single-flight, the learned Global contribution and explicit b_3. It hands each state to the caller as soon as it exists, so at most two outgoing states stay resident.
  - `explicit_orders` is the diagnostic arm.
- `coflo/training/global_training.py`:
  - training records and the online record source;
  - the Eq. 20 chunk loss;
  - the training loop, checkpoints and full-record evaluation;
  - `global_incident`, the production application of the generator.
- `coflo/training/targets.py`: the target kinds Yg and b<k>, and tracing stops at the deepest requested order.
- `coflo/rendering/transport_camera.py`: `trace()` runs the camera-side pass once and keeps the x2 query records; `read()` evaluates any state against them. States are read one at a time without repeating camera-side work. This is also the mechanism for reading a replaced state under an unchanged camera.
- `coflo/transport/field.py`: `FunctionalField.draw` samples the same distribution as `sample()` in two levels (cell, then node in the cell) with bounded memory. Coupling uses it.
  - `sample()` built a per-node table of the whole state on every launch, about 5 GB transient for a near state. That pushed the 5080 past its 16 GB into shared memory, where one response application took 29 s instead of 0.4 s.
  - `sample()` is unchanged; the frozen Phase A harness uses it.
- `experiments/coflo139/scenes_b.py`: `wl100_configs` and `TourConfig`, which build a WL101 case at a WL100 configuration exactly as the tour fixture builds a tour state.
- `tests/test_coflo_transport_b2.py`:
  - closed-box relations: rows sum to 1, open fraction 0;
  - the generator is linear, non-negative and zero for a zero source;
  - the two-level draw reproduces the state.
  - These tests and the earlier ones pass (16 tests).

### Development check (seed 11 training, seeds 139000 / 139500 camera; not evidence)

Near (I2) only. The operators are the WL101 ER closures compiled as in B2a (7 groups). Training ran online on the WL100 train split: 600 steps, 32 steps per visit, 32 launches × 4,194,304 packets per visit target. This is a mechanism check, not a training run.

- Full-record diagnostics on two WL100 validation configurations against 128-launch targets: relative L2 of the moments 0.44 on both; flux ratio (R, G, B) 0.99 / 0.98 / 1.11 and 1.04 / 1.02 / 1.18.
  - These numbers include the target's own node noise. Two independent 4-launch targets differ by 1.15 at node level and by 0.07 at address level.
- Camera comparison on WL100 validation row 0. Both sides are read through the same traced camera samples (256², 32 spp per half, 16 launches per state), on pixels with non-zero physical H:

| CoFLO state | Physical state | eps | SE | energy | verdict |
|---|---|---|---|---|---|
| Single-flight S C S s | b_2 | 0.055 | 0.024 | 1.007 | PRECISION_LIMITED |
| explicit S C (Single-flight) | b_3 | 0.066 | 0.028 | 1.015 | PRECISION_LIMITED |
| learned S C S Ê | b_4 + b_5 | 0.070 | 0.026 | 0.999 | PRECISION_LIMITED |
| sum (H) | b_2 + … + b_5 | 0.000 | 0.014 | 1.008 | – |

- b_4 + b_5 is 23.5 % of H at this configuration.
- Cost per state set at 16 launches on the 5080:
  - source 1.9 s;
  - each coupling plus response 3.4 to 4.4 s;
  - each response 0.4 s;
  - generator 0.35 s;
  - CoFLO response 16 to 18 s in total.
  - Peak device memory is 13.0 GB, including the physical probes of the check.
- Two defects were found and fixed during the check:
  - The untrained factor product was 10¹⁶ off scale (fixed by the output scale).
  - The per-node sampling table overflowed device memory (fixed by `draw`). Coupling fell from 14 s to 3.4 s per 16 launches.

## Correction to the Phase B2b development check (2026-12-20)

The B2b training loop (`coflo/training/global_training.py` in be32058a) computed the loss and its gradient but never called the optimiser step. Every B2b "training" run therefore left the generator at its initial weights with only the data-initialised output scale. The B2b development-check row "learned S C S Ê against b_4 + b_5: eps 0.070, SE 0.026, energy 0.999" above is the result of an **untrained** generator with a fitted scale, not of a trained one. The same omission was present in the new medium training loop and was found there: the kernel's loss stayed flat for 3,000 steps.

- Fixed in both loops. `tests/test_coflo_transport_b2.py` now checks that training moves the parameters and reduces the loss.
- B2b check repeated with the fix, on the same configuration and seeds (near, 600 online steps, seed 11; camera on WL100 validation row 0, seeds 139000 / 139500, 256², 32 spp per half, 16 launches):

| Quantity | untrained (scale only) | trained 600 steps |
|---|---|---|
| validation Eq. 20 loss (rows 0 / 1, 128-launch targets) | 2.06 / 2.28 | 0.22 / 0.24 |
| validation relative L2 of the moments | 0.44 / 0.44 | 0.32 / 0.33 |
| validation flux ratio (R, G, B), row 0 | 0.99 / 0.98 / 1.11 | 1.02 / 1.01 / 1.01 |
| validation flux ratio (R, G, B), row 1 | 1.04 / 1.02 / 1.18 | 1.07 / 1.07 / 1.09 |
| camera, learned ↔ b_4 + b_5 | eps 0.070, SE 0.026, energy 0.999, PRECISION_LIMITED | eps 0.086, SE 0.020, energy 1.033, PRECISION_LIMITED |
| camera, sum H ↔ b_2 + … + b_5 | eps 0.000, SE 0.014, energy 1.008 | eps 0.013, SE 0.017, energy 1.016 |

- The state-space loss falls by a factor of ten with training; the camera comparison at this budget does not separate the two generators (both PRECISION_LIMITED, SE 0.020 to 0.026).
- **Decision (evaluation design, brief D and the stop condition on physical fallback):** the Phase D protocols carry a scale-only generator arm (untrained weights, output scale fitted as in training) beside the trained generator, and report the state-space Yg error on held configurations as well as the camera comparison. A learned Global contribution is attributed to training only where the trained arm beats the scale-only arm at the frozen precision.

## Stage 2 Phase B2c formulation decisions: medium operator (2026-12-20)

These choices are made against the brief's required level (I3, F, G, the stop conditions), as the owner directed for B2.

1. **The medium response needs address-level structure beyond a low-rank latent.**
   - Diagnostic (`experiments/coflo139/medium_rank_diag.py`, output `results/coflo139/b2c_medium_diag/`): physical walks from every boundary address of the sss sphere (72 patches, 4,608 addresses, 4,096 walks per address in each of two independent halves, seed 139700).
   - Scattered albedo 0.651 / 0.448 / 0.301 (R, G, B); ballistic transmission 0.068.
   - SVD of the address-level scattered kernel against the half-to-half noise (relative noise of the mean kernel 0.18): the relative residual is 0.70 at rank 16, 0.54 at rank 32, 0.30 at rank 64, and reaches the noise only at rank 192 to 256.
   - Exits concentrate near the entry: the same-patch block carries 0.265 of the 0.651 red albedo; pair values fall from 4.1 × 10⁻³ (same patch) to 3.5 × 10⁻⁶ (opposite side).
   - A rank-24 latent (the size of the Global latent) would leave about 0.6 of the kernel unexplained. The operator is therefore a dense kernel on boundary address pairs, generated by networks of object-local pair features.
2. **Form of M (written in `coflo/transport/medium.py`).**
   - M = M_scat + M_ball, one interaction per excursion (WL101 event counting).
   - M_scat (learned): out_addr[a', c] = Σ_a K0[a, a', c] (e0[a, c] + Σ_i g_i[a, a', c] (e_i[a, c] − e0[a, c] / 2)). Here e0 and e_i are the flux and the first within-address moments (u, v, zenith, azimuth) of the incident state at entry address a.
     - g_i ∈ (−1/2, 1/2) keeps the kernel non-negative over the address.
     - K0 = α_a · p(a' | a): the entry address's scattered albedo times its exit distribution over all boundary addresses (softmax over a').
     - The exit within-address distribution is a mixture of 16 shared node modes, with weights from the exit address.
   - M_ball (physical, declared): the incident state on the boundary is sampled into entering rays, each crosses the domain to its exit by a ray query and keeps exp(−σ_t L) of its flux. This is the internal optical execution of the manuscript (Sec. 4.3, Eq. 23).
     - It is a non-learned component, of the same kind as the coupling C.
     - It carries 0.068 of the entering flux, against 0.651 / 0.448 / 0.301 for M_scat, i.e. 9.5 / 13.2 / 18.4 % of the medium's exit flux.
     - It is applied as a separate term, so every evaluation can read M_scat alone and report the learned share (stop condition on physical fallback).
3. **Training per asset on physical walks (reference-side computation).**
   - Walks start from every boundary address: unit flux at uniform points of the patch, in directions uniform in the bin's projected solid angle. Statistics are regenerated every 200 steps with fresh random streams.
   - Losses:
     - the cross-entropy of each entry's exit distribution against the sampled exits;
     - the relative error of α against the row totals;
     - normalised squared errors on the within-address entry moments, which train g only (through K0 their noisy targets bias the albedo, development observation);
     - normalised squared errors on the exit profiles.
   - Grounds for the cross-entropy: the exits are samples of each entry's exit distribution.
     - A linear squared error on the sparse pair entries left the far tail one to two orders of magnitude low and the albedo 7 % low.
     - Adding a row-total squared term to that loss recovered the albedo but moved the missing mass to the opposite side, 20 times too high there.
     - With the cross-entropy and the separate albedo, every distance band matches within a few per cent (development check below).
4. **Restricted geometry qualification (brief I3).**
   - A kernel is trained for one asset and is valid for that asset only.
   - Its inputs are object-local address features (positions, normals and bin directions in the asset frame), so it follows the asset under rigid edits.
   - Nothing in the operator is specific to a sphere: the addresses come from the surface carrier, and the features are generic. Stage 1's `SphereBoundaryKernel` is not used.
   - It is not presented as a general SSS architecture.
5. **Readout.**
   - With trace() / read(), a camera first hit on the medium boundary reads the outgoing states there directly: q gives n = 1, the Single-flight state n = 2 and the Global states n ≥ 3. The medium's outgoing state already is its camera-side response.
   - At x2 on the medium boundary, H reads the state as on any surface, and L2 reads the medium's q.
   - At medium-first pixels the readout covers interactions 1 … D−1, one order fewer than at surface pixels. b_D at those pixels is not part of the CoFLO estimate. The Phase D reference at those pixels is truncated the same way, or the deficit is reported.
6. **Medium in the Global training.**
   - The differentiable training path applies M_scat at address level on the medium patches, and M_ball as the expected address-level transmission matrix with the scattered exit profile (`ballistic_matrix`, `scattered_rows`).
   - Production samples the ballistic crossing at full lattice resolution.

## Stage 2 Phase B2c: medium operator (2026-12-20)

### Added

- `coflo/transport/medium.py`:
  - `boundary_addresses`;
  - `ScatterKernel`: albedo, exit distribution, within-address terms and exit profiles;
  - `MediumOperator`: dense K0 and K0·g on the boundary addresses, compiled once per pose. The deterministic `scattered` term and the sampled `ballistic` term are kept apart;
  - `ballistic_matrix` and `scattered_rows` for training.
- `coflo/training/medium_training.py`: `walk_statistics`, `train_kernel`, `save` / `load`.
- `coflo/transport/compose.py`: S includes the medium term on its boundary. `coflo_response` and `explicit_orders` take `medium`, and q is emitted whenever a medium is present.
- `coflo/rendering/transport_camera.py`: trace() keeps first hits on the medium boundary as x1 records. read() reads states at x1, or at x2 restricted to the medium boundary.
- `coflo/training/global_training.py`: `predict_rows`, `chunk_loss`, `train`, `initialise_scale` and `evaluate` take the medium; the optimiser step is fixed (correction above).
- `experiments/coflo139/scenes_b.py`: `representatives` now searches random points for material groups that cover no patch centre.
  - On the sss WL100 validation configuration, group 2 covers part of one patch and was missing, so `apply_response` had no operator for it.
  - Groups found at patch centres keep their former representatives.
- `experiments/coflo139/medium_rank_diag.py`: the address-level rank diagnostic above.
- `tests/test_coflo_transport_b2c.py`:
  - exit profiles are distributions;
  - the scattered term is linear, non-negative under strong within-address terms, zero for a zero state, writes only boundary addresses and ignores flux off the boundary.

### Development check (not evidence)

The kernel was trained on the sss WL100 train configuration 0 (15,000 steps, seed 21, 4,096 walks per address per refresh, 233 s on the 5080). It was checked on validation configuration 0 against independent walks and against physical light tracing.

| Check | Result |
|---|---|
| albedo, learned vs fresh walks (R, G, B) | 0.650 / 0.448 / 0.301 vs 0.651 / 0.448 / 0.301 |
| pair kernel, relative error vs fresh walks (2 × 4,096 per address) | 0.200; the noise of the walk estimate is 0.18 |
| mean pair value by centre distance, learned / walks | 4.15 / 4.14 × 10⁻³ (same patch), 1.22 / 1.23 × 10⁻⁴ (0.6–0.9), 4.5 / 4.6 × 10⁻⁵ (0.9–1.2), 3.56 / 3.55 × 10⁻⁶ (1.8–2.0) |
| M s on the medium boundary vs physical b_1 (totals, R / G / B) | M_scat 5.21 / 3.47 / 2.26, plus M_ball 0.17, against 5.40 / 3.65 / 2.45 |
| M s vs physical b_1, per-address correlation (R) | 0.996 |
| camera, q at x2 on the medium ↔ b_1 there | eps 0.058, SE 0.013, energy 1.016, PRECISION_LIMITED |
| camera, q at medium first hits (x1) ↔ b_1 there (12,634 pixels) | eps 0.168, SE 0.039, energy 0.982, NOT_EVALUABLE (SE above 0.015) |

- Camera scale: 256², 32 spp per half, 16 launches × 4,194,304 packets, seeds 139000 / 139500.
- Defects found in the course of the check:
  - the missing optimiser step;
  - the missing small material group;
  - the loss forms described in decision 3. The intermediate kernels (flat at the initial albedo; tail 10 to 100 times low; mass moved to the opposite side) are development states, not results.

## Stage 2 Phase B2d formulation decisions: material families (2026-12-20)

These choices are made against the brief's required level (E: material descriptor → learned intrinsic response, held descriptors; I4), as the owner directed for B2.

1. **One closure form for every surface family.**
   - The learned intrinsic response of a surface material is an ER closure: Lambert plus seven anisotropic GGX lobes, and for coated materials a refracted inner group with attenuation knots (WL80C–WL83 equations).
   - The closure is passive and reciprocal by construction, and is compiled to the lattice operator S_θ by sampling it (B2a).
   - Families differ only in descriptor layout and compiler network. The arm is C0 for single-layer families and ER for coated ones.
   - Changing a material changes the closure and nothing in the scene-level transport (brief E).
   - The WL101 ER materials (I2, I3) are such closures already (B2 decision 4). I1 uses the frozen WL83 ER compiler's held predictions (B2a).
2. **Family compilers (new: I4).**
   - `diffuse`: descriptor (r, g, b) reflectance, trained over [0.02, 0.98]³; reference Mitsuba diffuse.
   - `rough_conductor`: descriptor (α, r, g, b), isotropic GGX roughness log-uniform in [0.01, 0.6] and specular reflectance in [0.05, 1]³, no Fresnel. This is the conductor of the WL138 floor (`material: none`); reference Mitsuba roughconductor.
   - Recipe as WL83: MLP descriptor → 256 × 3 SiLU → 64 raw, decoded with the passivity-certified decode.
     - The loss is the WL82 per-incidence directional metric (normalised L1 of f cos plus the albedo error) at importance-sampled outgoing directions. The compiler learns the response and never regresses onto physical parameters.
     - Adam with cosine 10⁻³ → 10⁻⁵, warm-up 1,000, clip 1.0, 128 descriptors × 16 incidences per step, selection on validation.
   - Reference data are exact Mitsuba evaluations (reference-side):
     - 64 incidences cos-uniform in [cos 88°, 1] per descriptor;
     - 64 outgoing directions per incidence, half drawn by the BSDF's sampling and half cosine-distributed, weighted by the balance-heuristic mixture density.
3. **Held descriptors.**
   - Every population excludes a box of half-width 0.05 in normalised descriptor space around each scene descriptor, so the scene materials are held.
   - The held set is the scene descriptors plus independent random descriptors.
   - Control: per-descriptor direct closure fits with the same objective (no conditioning). These separate the closure's capacity from descriptor conditioning, as in WL138B.
4. **Parameter recovery is declared, not counted.**
   - For the diffuse and the no-Fresnel GGX conductor families, the physical response is fixed by three or four parameters, and the closure contains the same lobe forms. The compiler's agreement there is close to recovering the physical parameters. Development example: the floor descriptor compiles to lobes with α ≈ 0.024–0.030 and lobe weights summing to 0.82; reflectance 0.7 compiles to λ_0 = 0.701 plus 0.019 in residual lobes.
   - Following the brief, this agreement is not counted as learned-transport evidence. The learned transport of I4 is the Global generator (D = 16: b_4 … b_15), tested against its scale-only arm (correction above), and the composition through the learned responses.
5. **Textures.**
   - A bitmap reflectance gives its mean as the group descriptor. The group operator is compiled from the closure at that descriptor and divided by it, and the per-point RGB scale restores the texel albedo (B2 decision 5).
   - This assumes the diffuse family's learned response is proportional to reflectance. That holds exactly for the physical family and approximately for the learned closure (residual lobes, above). Phase D reports the textured group separately.
6. **I4 configurations.**
   - The Global generator for I4 trains on rigid configurations of the evaluated scene: 64 sphere centres × 4 light positions.
     - The sphere stays at the evaluated height, with x in [−1, 1] and z in [−1, 0.6].
     - The light keeps its evaluated height and orientation, with x in [−1, 1] and z in [−1, 0].
     - Every position is at least 0.15 from the evaluated views' positions.
   - Validation: 4 × 2 further configurations.
   - `AreaConfig` builds a configuration exactly as the fixture builds its views. At the baseline positions its render is bit-identical to the fixture's.

## Stage 2 Phase B2d: material families (2026-12-20)

### Added

- `coflo/materials/closure.py`: the ER closure in torch.
  - Contents: decode, evaluation, the compiled 69-float state and the WL82 metric, ported from WL80C–WL83.
  - Equivalence checks on 65,536 random pairs:
    - decode and evaluation are identical to the WL82/WL83 torch code (maximum difference 0);
    - the compiled state is bit-identical to the WL83 one;
    - the Dr.Jit runtime `coflo.materials.er` agrees with the torch evaluation to a relative 7 × 10⁻⁷.
- `coflo/materials/families.py`: the `diffuse` and `rough_conductor` families.
- `coflo/materials/compiler.py`: reference data, `Compiler`, `train`, `evaluate`, `oracle_fit`, `save` / `load`.
- `experiments/coflo139/scenes_b.py`:
  - `material_descriptors`: a scene's surface BSDFs read as family descriptors; unsupported types raise.
  - `learned_operators`: group operators compiled from the learned compilers.
  - `AreaConfig`, `area_configs`: the I4 configurations.
- `tests/test_coflo_materials_b2d.py`:
  - torch closure against the runtime, with the passivity certificate;
  - the reference weights integrate the response (diffuse albedo within 2 %; conductor albedo below its reflectance);
  - compiler training reduces the metric.
  - All 24 package tests pass.

### Development check (not evidence)

Small populations: 1,024 training descriptors, 64 validation and 64 held descriptors plus the scene descriptors, 4,000 steps, seed 5. Oracle fits: 3,000 steps.

| Family | held scene descriptors, metric | other held, mean / median / max | oracle on the same held sets |
|---|---|---|---|
| rough_conductor | 0.0024 (floor) | 0.014 / 0.009 / 0.078 | 0.0073 (floor), mean 0.016 |
| diffuse | 0.0037, 0.0066, 0.0045, 0.0028, 0.0058 | 0.0054 / 0.0032 / 0.039 | 0.0045–0.0077, mean 0.0074 |

- The oracle fits are worse than the compiler at this budget, so 3,000 direct-fit steps under-fit. The Phase C oracle budget is set so that the oracle converges.
- I4 baseline with the learned operators (one representative per group, 4,096 samples per incident node). Camera H buffer against physical light tracing (32 launches × 4,194,304 packets, 64 spp per half, 256², seeds 139000 / 139500):

| Comparison | learned operators | B2a physical-response operators |
|---|---|---|
| q = S s against b_1 | eps 0.040, SE 0.003, energy 1.001, ADEQUATE | eps 0.020, SE 0.003, energy 0.999, ADEQUATE |
| Single-flight S C S s against b_2 | eps 0.030, SE 0.003, energy 1.009, ADEQUATE | eps 0.027, SE 0.004, energy 1.008, ADEQUATE |

- Group albedo, learned against physical-response operators: floor 0.814 / 0.814. Diffuse groups (unit operators) 0.999–1.003 against 1.000.

## Stage 2 Phase B2e formulation decisions: dielectric domain and sequence-resolved arms (2026-12-20)

These choices are made against the brief's required level: I5 requalifies the established dielectric capabilities and preserves their positive evidence, and I6 asks for heterogeneous interaction sequences through actual learned contributions with no separate transport implementation. Each item gives the choice, then the reason.

1. **The dielectric domain is the WL130B composition, wrapped as an intrinsic response of the shared framework.**
   - Choice: `DielectricOperator` D runs `coflo.transport.dielectric.propagate_atoms` with the frozen WL130B boundary network (`LearnK`, C2_SMOOTH checkpoints 13001 / 13002, `results/mch130/stageT/`). Between interface events, the internal coupling is exact. `PhysK` is the physical control arm through the same composition.
   - D is applied wherever S is applied: in the first response, the Single-flight state, the Global path and the diagnostic explicit orders.
   - Reason: this is the manuscript's optical-domain composition (Eq. 2), and the brief forbids another framework. Using it unchanged is what lets I5 preserve the WL130B evidence.
2. **Event counting.**
   - Choice: one excursion through the domain counts as one interaction, the WL101 rule already used for the medium.
   - The physical tracer gets `dielectric_walk`. It samples the scene's own Mitsuba BSDF at the entry hit and at every interior hit until the path leaves; the default limit is 32 interior hits.
   - Reason: b_n and the learned states must count orders in the same way.
3. **Exterior interface at ray level, on both sides (diagnosed, below).**
   - Choice, incidence: the rays that reach the boundary go into D as atoms. These are the coupled or emitted rays, kept beside the incident state by `BoundaryRays`.
   - Choice, exits: D encodes its exits into the outgoing state, which is what the camera reads on the boundary. It also keeps them as rays (`ExitRays`), and the next coupling traces those rays in place of the boundary rows of the outgoing state.
   - Reason: WL130B also exchanged rays with the room. Both projections lose information at a delta interface. The incident lattice's 64 directional bins blur the sharp map from incident direction to exit position and direction. The outgoing lattice blurs the caustics that the exits focus onto receivers.
   - The development checks below locate the loss on both sides. A binned interface would therefore degrade an established capability, which I5 forbids.
   - The lattice interface stays as a diagnostic arm (`interface="state"`) that measures the information loss (brief F).
   - Limitation: the learned incident Global state E has no rays, so D takes E as a state.
4. **Camera side.**
   - Choice: at a dielectric boundary, the camera-side response is the physical excursion in radiance mode.
     - At x1, its continuation is the path to x2, weighted by the excursion weight. A continuation that reaches an emitter is direct light at x1 (L1), because a smooth interface admits no next-event estimate.
     - At x2 on the boundary, H reads the state there, as on any surface. The excursion's continuation to an emitter is L2.
   - Reason: Eq. 18 evaluates the actual material at the camera-side vertices for every surface. The dielectric is treated in the same way, so the learned D enters the camera through the states read by H.
   - This differs from the medium, where L1 and L2 at the boundary read the learned q because M's scattering is learned.
5. **Truncation.**
   - Choice: D runs with at most 16 internal hits and keeps the WL130B flux ledger for each call. The trapped remainder is 2.7 × 10⁻⁵ of the input on S128.
   - Reason: 64 hits cost 14.3 s per launch against 3.75 s for 16, with no measurable change.
6. **Learned-computation accounting for the smooth sphere.**
   - The learned part of the smooth WL130B boundary response is the energy split (reflected and transmitted fractions) at each interface event. Directions are the exact mirror and Snell priors, and the internal coupling is exact.
   - Across 4,001 incidence angles on both sides, the split differs from Fresnel by at most 2.0 × 10⁻³ (mean 1–6 × 10⁻⁵) for both seeds. The directions are identical to rounding.
   - The learned and physical arms are therefore indistinguishable at camera precision (below). That this split carries the transport is shown by the per-event comparison above and by a Phase D ablation arm with an uninformed split, the incidence-averaged Fresnel fraction. The ablation tests whether the camera metric detects the split.
   - This is reported as the established WL130B design. It is not presented as new learned transport.
7. **Fixture.**
   - `DielectricRoom` is the WL130B S128 configuration (D01 room, smooth glass sphere r = 0.3, ior 1.5, spherical emitter r = 0.15) with the recorded S128 camera, built as a Mitsuba scene with a surface carrier.
   - Its domain geometry and pose come from the scene description. Only the sphere domain is wired, the one shape I5 and I6 need.
8. **I5 requalification.**
   - Choice: `experiments/coflo139/requalify_i5.py` reruns the Stage 1 canonical S128 and L132 workloads into `results/coflo139/i5_requalify/` and compares every saved receiver map, ledger and camera array bitwise with `results/coflo139/stage1/canonical`. `stage1.py`, whose output directory is the Stage 1 evidence, is not touched.
   - Reason: the brief asks for requalification after shared framework changes.
   - The Stage 1 path (`coflo.transport.optical_room`, `coflo.rendering.optical_room`, `coflo.transport.dielectric`) imports none of the modules changed in B2, so bitwise identity is the expected outcome.
   - It runs in Phase D after the protocol freeze.
9. **I6 sequence-resolved arms, all in the shared framework.**
   - Choice, learned side: a sequence is selected inside the same operators. `apply_response(groups=...)` restricts S to material groups, and a domain operator is included or omitted.
   - Choice, physical side: `trace_light(allow=...)` absorbs disallowed interactions at each order, and `probe_states` passes it through.
   - Fixtures:
     - diffuse → glossy and glossy → diffuse on I4 (diffuse walls, rough-conductor floor);
     - glossy → glossy on I2 (near-mirror groups);
     - surface → medium → surface on I3;
     - reflection or transmission → diffuse on `DielectricRoom`.
   - The sequences are second order, so they need no Global generator.
   - Reason: the brief requires actual learned response contributions and no separate transport implementation for any of these fixtures.

## Stage 2 Phase B2e: dielectric domain and sequence filters (2026-12-20)

### Added

- `coflo/transport/domain.py`: `DielectricOperator` (ray and state interfaces, ledgers, `used` records which interface served a call) and `ExitRays`.
- `coflo/transport/coupling.py`: `BoundaryRays`. `source_state` and `couple` take an optional capture.
- `coflo/transport/compose.py`:
  - `_source` and `_couple` capture boundary rays for ray-interface domains.
  - `_couple` traces the domain exit rays in place of their boundary rows; it zeroes those rows during sampling and restores them afterwards.
  - The Single-flight state keeps its exit rays across the host round trip.
- `coflo/physical/tracing.py`:
  - `dielectric_spec_index` and `dielectric_walk`;
  - `scatter` runs dielectric hits through the excursion;
  - `trace_light(allow=...)`.
- `coflo/training/targets.py`: `probe_states(allow=...)`.
- `coflo/transport/operator.py`: `apply_response(groups=...)`.
- `coflo/rendering/transport_camera.py`: the camera-side dielectric excursion at x1 and x2 (decision 4).
- `experiments/coflo139/scenes_b.py`: `DielectricRoom`, `WL130B_CHECKPOINTS`. The dielectric boundary is group −1, so no surface response applies there.
- `experiments/coflo139/requalify_i5.py` (decision 8; not run).
- `tests/test_coflo_transport_b2e.py`:
  - D with PhysK on a lossless sphere conserves flux through both interfaces: exits plus trapped equal the entering flux to 10⁻⁵, and every exit is encoded and kept as a ray;
  - interface selection;
  - `BoundaryRays` keeps front-side rays of its boundaries per launch;
  - group filter: the group responses sum to the full response, and each is zero off its group;
  - allow filter: nothing allowed gives zero; floor only gives a nonzero floor state and nothing elsewhere;
  - coupling traces the exit rays exactly once and restores the boundary rows.
  - All 31 package tests pass.

### Development checks (seeds 139000 / 139500; not evidence)

Setup:
- S128 room at 256²; 32 spp per half; 8 launches × 4,194,304 packets.
- Surface operators from the B2d development diffuse compiler (one representative per group, 4,096 samples per incident node).
- D with 16 internal hits.
- Physical targets from light tracing with `dielectric_walk`.

Identical beams (2²⁰ rays, three directions) through the Mitsuba walk and the WL130B composition with PhysK give the same exits:
- exit flux 1.000 against 0.99999;
- order-0 reflection 0.090;
- exit-direction and exit-position histograms agree to about 3 × 10⁻⁴ per bin.

The glass physics of the two implementations therefore agrees, and the remaining differences come from the interface.

Glass state totals: q 0.6221 / 0.6210 in the two halves, against physical b_1 0.6214 / 0.6213, in every arm. Camera comparisons:

| Comparison | lattice interface (`state`) | ray incidence only | ray incidence and exit rays (adopted) |
|---|---|---|---|
| q read at x2 against b_1 | eps 0.200, SE 0.013, INADEQUATE | eps 0.008, SE 0.005, ADEQUATE | eps 0.008, SE 0.005, ADEQUATE |
| Single-flight S C S s against b_2 | eps 0.103, SE 0.014, INADEQUATE | eps 0.065, SE 0.014, PRECISION_LIMITED | eps 0.017, SE 0.006, ADEQUATE |
| sequence glass → surface, S C D s against physical b_2 with allow (glass at order 1, not glass at order 2) | eps 0.503, SE 0.033 | — | eps 0.089, SE 0.014 |

Notes on the table:
- The learned and physical boundary arms gave the same eps to the third decimal in every row (decision 6).
- The sequence rows are NOT_EVALUABLE under the three-state rule at this budget.

Localisation:
- Reads at x2 on room surfaces agree in every arm: eps 0.000, SE 0.011, energy 1.001.
- With the lattice interface, the q error comes entirely from reads at x2 on the glass: eps 0.229, SE 0.011. The per-patch glass state differs from b_1 by 4.4 % (L1). Feeding the source rays as atoms gives 0.8 % and eps 0.005 at the same read.
- On the output side, the room incident state built from the binned glass outgoing state differs from the one built by tracing the exit rays by 21.7 % per patch (L1). The half-to-half noise is 0.8 % and the totals agree (1.0004).
- With exit rays, the remaining Single-flight residual sits in the image blocks seen through the glass, where the reference's own half-to-half noise is 0.3–0.45 per block.

Open item: the glass → surface sequence keeps eps 0.089. The caustic on the receiving surfaces enters the surface responses through the 7 × 7 incident lattice, which is shared by all surfaces. Phase D separates this term with the physical-response operator arm (B2a) as its oracle.

Camera buffers: EMIT is zero, because the camera does not see the emitter directly. L1 and L2 include the excursion continuations.

Timing: an S128 half with three arms takes about 110 s. Most of it is the two dielectric calls per arm and the 3-order physical probes.

## Stage 2 Phase C protocol freeze: training of the learned components (2026-12-20)

Phase C trains the learned components that Phase D evaluates. It issues no verdicts. The frozen protocol is `experiments/coflo139/protocol_phase_c.json`, the driver `experiments/coflo139/phase_c.py`, and the chain `experiments/coflo139/run_phase_c.sh`. Output goes to `results/coflo139/phase_c/`. Everything runs on the local RTX 5080.

### Frozen design

- Family compilers (B2d), diffuse and rough_conductor:
  - 4,096 training, 256 validation and 256 held random descriptors. Descriptors within a 0.05 normalised box of a scene descriptor (I4 baseline, DielectricRoom S128) are excluded. The scene descriptors themselves are held.
  - References use 64 × 64 directions. Training runs 40,000 steps, and the checkpoint with the lowest validation metric is selected.
  - Oracle fits at 10,000 and 30,000 steps per held descriptor record the representability floor. The 30,000-step fit is reported.
- Medium kernel (B2c): I3 sss, WL100 train row 0 with lighting 0, 30,000 steps. The check compares the kernel against walk statistics from two independent seeds and reports the noise floor.
- Fixed group operators (B2a, B2d):
  - near and sss: compiled from the WL101 ER closures at WL100 train row 0, two representatives per group;
  - area: the Phase C compilers evaluated at the I4 baseline descriptors.
- Global generators (B2b), near (depth 6), sss (depth 6, with the Phase C medium operator built per configuration) and area (depth 16):
  - 20,000 steps, 32 steps per visit, online targets (32 launches × 4,194,304 packets per visit, fresh target noise every visit);
  - training configurations: the WL100 train split with 4 lightings per geometry, and area_configs('train') (64 spheres × 4 lights);
  - validation every 2,000 steps on two fixed validation records (128 launches). The checkpoint with the lowest mean Eq. 20 validation loss is selected; the final weights are kept too;
  - a scale-only arm (untrained weights, output scale initialised on the first training record) is saved before training for Phase D.
- Seeds are in the protocol. None coincides with a development seed (11, 139000, 139500) or with a Phase A seed.

### Development record (not evidence)

- A smoke run at tiny settings (scratch output) passed every step.
- It exposed two GPU memory defects in the generator validation path, both fixed before the freeze:
  - The validation build ran while the training record was resident, and the allocator kept 4.35 GB reserved but unused, so the sss build ran out of memory. The checkpoint callback now releases the cache before each build.
  - `global_training.evaluate` made a full float32 copy of the target (2.76 GB on sss) just to sum it. The total is now accumulated per chunk; the value is the same up to summation order.
- Full-scale probe, one visit (record build plus 32 steps) at the protocol settings:

  | Case | Seconds per visit | Validation build | Peak torch memory |
  | --- | --- | --- | --- |
  | near | 16 | 40 s | 7.0 GB |
  | sss | 33 | 107 s | 7.8 GB |
  | area | 22 | 108 s | 5.0 GB |

- Two generator cases run concurrently fill the 16 GB card, and the first area record build took 91 s instead of 17 s. The chain therefore runs sequentially.
- Expected duration: compilers and medium about 30 min; generators about 3 h (near), 4.4 h (area) and 6.3 h (sss).
- The 31 package tests pass after the changes.

## Stage 2 Phase C implementation correction: Dr.Jit malloc cache (2026-12-20)

This corrects how the frozen Phase C chain uses device memory. Protocol settings, seeds, data and selection rules are unchanged. The owner approved the stop and restart on 2026-12-20.

### Observation

- The chain, launched at 13:38 on cc10b1d3, finished the compilers, the medium kernel and the three operator sets (14:28), each with attempt 1 OK.
- generator near slowed down while it ran:
  - Steps took 0.50 s each up to step 3,000, the same as the probe, and 2.7–2.8 s each from step 6,000 on.
  - The validation at step 2,000 took 104 s; the one at step 4,000 took 1,716 s.
  - Validation mean loss was 0.201 at step 2,000, 0.186 at 4,000 and 0.191 at 6,000.
- At step 7,800 the training process alone held 15.6 GB of dedicated GPU memory and 1.7 GB of shared (host) memory. No other process held more than 0.7 GB. Peak torch allocation was 8.8 GB. The rest is Dr.Jit's malloc cache: Dr.Jit keeps the freed buffers of each record build, and nothing in the package or the driver flushed it. Once dedicated memory filled, the WDDM driver paged to host memory.
- The probe covered only a few visits, so the cache had not yet grown when it was measured.

### Correction

- Added `coflo.training.global_training.release_device_memory()`, which calls `torch.cuda.empty_cache()` and then `drjit.flush_malloc_cache()`.
  - `train()` calls it before every record load and after scale initialisation.
  - The Phase C validation callback calls it before and after each validation build.
- The aborted near attempt was stopped at step 7,800 (about 3.1 h). The generator keeps no optimiser state, so near restarts from step 0.
- The aborted attempt's outputs are kept, not used, under `results/coflo139/phase_c/aborted_near_20261220/`: its log, chain log, selected and last checkpoints, and scale-only arm.
- The finished compiler, medium and operator outputs are reused, because the chain skips steps whose output exists.
- The 31 package tests pass.

### Second attempt and the per-launch release (2026-12-20)

- The restarted near attempt (842d19b7, 17:41) ran at the probe rate:
  - 0.50 s per step through step 3,900;
  - validation at step 2,000 took 111 s, with mean loss 0.207;
  - process memory moved between 4 and 14 GB.
- The validation at step 4,000 (18:16) then slowed down as in the first attempt.
  - The process held 15.1 GB dedicated memory and 0.65 GB shared (host) memory.
  - A py-spy stack dump showed it in the first validation build (`probe_states`), at launch 82 of 128, after 27 minutes. The whole step-2,000 validation had taken 111 s.
  - The per-visit flush does not reach inside one 128-launch build, where the two caches still grow together.
- The first attempt also slowed at its step-4,000 validation, which took 1,716 s. The record the validation builds is the same at every checkpoint. Which state at step 4,000 pushes the build past the device was not identified.
- Correction:
  - `release_device_memory()` moved to `coflo.physical.interop`; `global_training` re-exports it.
  - `probe_states` and `source_state` now call it after every launch.
  - The validation log entry also records the free device memory (`free_gb`).
- The second attempt was stopped at step 4,000, inside that validation. Its outputs are kept, not used, under `results/coflo139/phase_c/aborted_near_20261220b/`.
- Full-scale memory probe (scratch, not evidence):
  - Setup: the real Phase C near operators, three cycles of 96 training steps followed by both validation builds (128 launches each), with process memory sampled every 4 s.
  - Every build took 40 s, and evaluation 0.6 s.
  - Training took 48 s per 96 steps, i.e. 0.5 s per step including record builds.
  - Free device memory after each build was 7.5 GB, peak torch allocation 7.1 GB, and the process maximum was 12.7 GB dedicated memory with no shared (host) memory.
- The 31 package tests pass. near restarts from step 0.

### Third attempt: transient OptiX compile failure, and resumable generator training (2026-12-20)

- The third near attempt (d5a12b0e, 18:44) ran without memory pressure:
  - validations at steps 2,000, 4,000 and 6,000 took 88, 86 and 89 s, with mean loss 0.205, 0.185 and 0.192;
  - free device memory after each validation was 9.6, 9.0 and 8.0 GB;
  - process maximum 12.9 GB dedicated; 0.56–0.99 s per step.
- Shortly after step 9,400 (20:20) the process died in a record build. Dr.Jit reported "Critical Dr.Jit compiler failure: jit_optix_compile(): optixModuleGetCompilationState() ... 0x2363", and OptiX gave no message beyond "Module compilation failed".
- The chain's retry restarted near from step 0. That retry was stopped after 4 minutes.
- The failure did not reproduce:
  - I replayed the seeded visit order; it matches all 95 logged visits.
  - In a fresh process, the records of visits 293–295 (configurations 303, 267 and 508, with their visit seeds) build normally in 14–15 s each.
  - Host memory was not short (46.7 GB of 63.6 GB free), and the System log shows nothing relevant at that time.
  - It is recorded as a transient OptiX compile failure of unknown cause.
- Generator training is now exactly resumable:
  - The checkpoint written every 2,000 steps holds the weights, the optimiser state, the visit-order generator and torch RNG state, the position in the visit order (including a position inside a visit), the history, and the driver's validation record with a CPU copy of the selected weights.
  - The checkpoint is now written after the validation of its step.
  - On a relaunch the Phase C driver resumes from `<case>_generator_last.ckpt` when it exists. It does not re-initialise the scale or rewrite the scale-only arm, and it rewrites `<case>_generator.pt` from the checkpoint's selected weights.
  - A resumed run takes the same visit order, patch draws and learning-rate schedule as an uninterrupted one. The record of an interrupted visit is rebuilt with its own (index, visit) seed. Target noise is identical; the build itself may differ by float summation order.
- The chain now reruns a failed step up to three times; generator steps resume.
- Checks:
  - New package test `test_resumed_training_matches_uninterrupted`: a run stopped inside the step-24 checkpoint resumes from step 16 inside a visit, with the same (step, configuration, visit) sequence and losses within 1e-4 of the uninterrupted run.
  - Driver smoke at tiny settings (scratch): an injected crash in the step-40 validation, then a relaunch that resumed at step 20 inside visit 1, kept the step-20 validation and finished 60 steps.
  - The 32 package tests pass.
- The third attempt's outputs are kept, not used, under `results/coflo139/phase_c/aborted_near_20261220c/`, including both chain logs. near restarts from step 0.

### Fourth attempt: the OptiX failure recurs at the same visit; the resume carries the run past it (2026-12-20)

- The fourth near attempt (2d7b7faf, 20:32) ran at 0.49–0.92 s per step, measured over 500-step windows.
- It died at the same point as the third attempt: after step 9,400, in the record build of visit 294 (configuration 267), with the same "jit_optix_compile() ... 0x2363" failure (22:14).
- Both processes had started from step 0, so the failure is deterministic for that process history. A fresh process that builds visits 293–295 does not fail.
- The chain's retry resumed from the step-8,000 checkpoint (visit 250, position 250).
  - The resumed run reproduces the interrupted one: step 9,400 loss 0.6001124 against 0.6001124 (difference 6e-8), grad norm 0.02681221 against 0.02681226.
  - It built visit 294 without error and continued (step 9,700 at 22:30).
- The cause is not identified. Since the failure depends on what the process has compiled before, a run may meet it again after a similar number of visits. The chain retries each step up to three times, and each retry resumes from the last checkpoint.

### Process limit: generator training in fresh processes (2026-12-21)

- The resumed fourth attempt died again at 23:55, after step 17,500 (visit 547), with the same OptiX failure.
  - That process had started at visit 250 and built 297 training records; the processes that started at step 0 died after 294.
  - The failure therefore follows the number of records (Mitsuba scenes) one process has built, at about 300, not a configuration.
- The chain's third try resumed from step 16,000. 125 visits remain, inside the limit.
- area and sss need about 625 visits each. With failures at that rate, each would use three of the chain's four tries.
- Change to the Phase C driver; area and sss start under it, near finishes under the previous code:
  - `phase_c.py generator <case>` is now a supervisor that runs training as a sequence of fresh processes, up to 16. It stops after three failures in a row.
  - Each process resumes from the last checkpoint and ends right after a checkpoint once it has built 180 records (training and validation), with exit code 75.
  - `global_training.train` gained `stop_after_checkpoint`.
- Checks:
  - Smoke at tiny settings (scratch), with the limit set to 3 builds: four processes, each resuming at its predecessor's checkpoint (steps 16, 32 and 48), completed 60 steps with validations at 16, 32, 48 and 60.
  - The supervisor's spawn path was checked with an unknown case: three child failures, then exit 1, with no output written.
  - The 32 package tests pass.

### Phase C completed (2026-12-21)

- The chain `wl139_phase_c` ended DONE at 11:33.
  - near finished at 00:36 under 2d7b7faf, on the third try, which resumed from step 16,000.
  - area (00:36–04:49) and sss (04:49–11:33) ran under the supervisor of ea27a0f4. Each used four fresh processes: three process-limit exits, three resumes, and no failure.
- Validation mean loss (2 records, every 2,000 steps); the selected weights are the lowest:

| case | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 | 14,000 | 16,000 | 18,000 | 20,000 | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| near | 0.2032 | 0.1867 | 0.1907 | 0.2090 | 0.1824 | 0.1831 | 0.1892 | 0.1765 | 0.1790 | 0.1787 | step 16,000, 0.1765 |
| area | 0.2512 | 0.2991 | 0.2398 | 0.2796 | 0.2564 | 0.2191 | 0.2677 | 0.2325 | 0.2130 | 0.2191 | step 18,000, 0.2130 |
| sss | 0.1137 | 0.0992 | 0.1035 | 0.1059 | 0.1068 | 0.1043 | 0.1106 | 0.0977 | 0.0992 | 0.0995 | step 16,000, 0.0977 |

- Flux ratio of validation record 0 at step 20,000 (per channel): near 0.987/0.987/0.988, area 0.936/0.973/0.976, sss 0.958/0.954/0.952.
- Outputs in `results/coflo139/phase_c/` (5.5 GB, gitignored): per case `<case>_generator.pt` (selected), `_final.pt` (step 20,000), `_scale_only.pt`, `_last.ckpt`, `_history.json`, `_generator.log`; chain log `run.status` and `logs/`.
- These are training-time validation numbers only. They are not Phase D evidence; no protocol was frozen on them.

## Stage 2 Phase D implementation: camera-independent scene state and the evaluation driver (2026-12-21)

### Added to the package

- `coflo/transport/scene_state.py`, class `SceneState`. It owns the camera-independent state of one configuration and its lifecycle.
  - `build(...)` runs `coflo_response` once and keeps every emitted outgoing state (q, single, learned, explicit and any arm) on the host, with its domain exits, timings and events.
  - `field(name)` returns a state on the device, and `read(camera, samples, names, where, medium_only)` reads it through any camera's records. A second camera reads the same state; nothing is rebuilt.
  - Identity: the hash of the configuration (geometry, lights, poses), the parameter hash of every learned component and the carrier hash. `matches(...)` reports whether a state still belongs to a configuration. An edit is detected, never silently reused.
  - `to_dict` / `from_dict` serialise a state for the stale-state arm; `release` frees it; `nbytes` feeds resource accounting.
- `compose.coflo_response(..., arms=None)`: further generators (here the Phase C scale-only arm) are evaluated on the same source state and the same coupling seed as the production generator. Each emits `learned_<name>`. The production states are unchanged.
- `tests/test_coflo_scene_state.py`, 5 tests on the Box scene:
  - state names are kept on the host;
  - an arm with the production generator reproduces `learned` (relative difference below 1e-6);
  - two cameras read one state without a rebuild, and the read equals the camera's own read;
  - identity detects configuration, parameter and pose edits;
  - release frees the state.

### GPU memory changes (results preserved)

A full-scale probe of the sss configuration (`sss:0`, the protocol settings) peaked at 18.6–21 GB of torch memory, above the 16 GB card. Windows then paged to shared host memory, and the build took 297 s (558 s in a second probe). Three changes, none of which changes what is computed:

- `MediumOperator.ballistic` (`coflo/transport/medium.py`):
  - It drew its packets from a full-size copy of the incident state, with the non-boundary rows zeroed (2.4 GB for a 7 × 7 state). It now draws from the boundary rows alone and maps the drawn cells back through the sorted boundary patch list. Zero-mass rows change neither the cumulative masses nor the random stream.
  - The lattice deposit of a whole launch held several GB of temporaries; it now runs in chunks of 2^20 packets.
  - Check against the former code (sss, 2 launches × 2^20 packets, same seed): maximum absolute difference 2.2e-11 against a maximum of 1.6e-4 (relative 1.4e-7), sum ratio 0.9999999. That is the float32 order of the atomic deposit, which is nondeterministic even within one version.
- `coflo_response` keeps the source state on the host while the generator does not need it.
- `coflo_response` releases both allocator caches (`release_device_memory`) after each generator pass. A probe showed the pass left torch's cache holding GBs that Dr.Jit then could not get, and 4 GB were paged.
- `compose.explicit_orders` (the diagnostic repeated-composition arm) kept the previous order and the start state resident while the next order was coupled and responded; each order is now dropped once it is coupled. The calls and seeds are unchanged.

Probe after the changes, one production state build plus the scale-only arm (development, not evidence):

| Configuration | Build | Peak torch memory | Camera read (4 bands) |
| --- | --- | --- | --- |
| sss:0 | 71 s | 12.4 GB | 2.1 s |
| near:0 | 41 s | 10.8 GB | 1.0 s |
| area:baseline | 28 s | 7.7 GB | 0.5 s |

No shared-memory paging remained (shared usage 0.11 GB at most).

### The driver

- `experiments/coflo139/phase_d.py`, steps `reference`, `group`, `sequence`, `dielectric`, `requalify` and `accounting`.
  - `group` builds one SceneState per configuration and half, and reads it at every listed camera pose. Pose B has no build of its own.
  - The stale arm keeps the pre-edit state of the same half in host memory and reads it through the edited configuration's camera records.
  - Each half is atomic (a partial half is deleted and rerun), and `records.json` is saved after each configuration.
- `experiments/coflo139/phase_d_score.py` scores the rows and findings into `scores.json`.
- `experiments/coflo139/run_phase_d.sh` is the chain (each step up to four attempts; a relaunch skips finished output).
- A development override (`COFLO139_D_DEV`) moves output and scale for smoke runs only.
- The chain runs in two lanes:
  - The references run beside the coat and area sequences, the dielectric step and the I5 requalification, whose timings are not accounting rows. The WL84 references are host-bound, at about 5 % GPU load.
  - The groups, whose timings are accounting rows, run alone after the lanes join, as do the near and sss sequences.
- Driver memory hygiene, found in full-scale group checks (the second configuration of a group peaked 2.7–3.1 GB above the first):
  - the production state is built before any camera is traced, an added pose's camera records are dropped after its read, and the loop names that held the previous configuration's camera records are deleted with it;
  - the physical-probe loop name kept the last probe state (3 GB) past the configuration;
  - the sequence and dielectric steps now free every object of a half (camera records, operators, the medium operator) before the next half builds its own.

### Development record (not evidence)

- A smoke run at tiny settings (scratch output; 64 × 64, 4 spp, 2 launches) passed every step: all references, groups, sequences, the dielectric step, accounting and the scorer.
- The 37 package tests pass after the changes.
- Full-scale development runs (scratch output) used the protocol seeds, because the override changes only output and scale. Only memory, time and array sanity were inspected (finite, non-negative, shapes); no row, metric or verdict was computed from them:
  - references: near:0 61 s, area:baseline 288 s, coat test83_iid_1_L2 460 s (two halves each);
  - the near group under the earlier driver: 978 s, with paging in its second configuration;
  - after the changes, sss:0 and sss:2 (half 0): peak torch memory 11.9 and 12.0 GB; 165 s and 160 s per configuration and half; device shared usage at most 0.54 GB;
  - area:baseline (half 0): peak 7.4 GB, 150 s.

## Stage 2 Phase D protocol freeze: evaluation of the canonical framework (2026-12-21)

The frozen protocol is `experiments/coflo139/protocol_phase_d.json`. It holds the question, scale, seeds, arms, controls, ROIs, metric, primary rows, findings D1–D8, stop rules and declared limitations. The code is listed in its `code` field. Output goes to `results/coflo139/phase_d/`. Everything runs on the local RTX 5080, using the Phase C selections (near step 16,000, area step 18,000, sss step 16,000) and their scale-only arms.

### Frozen design (summary; the protocol file is authoritative)

- Scale: 256 × 256; the transport camera uses 64 spp per half. The state uses 32 launches × 4,194,304 packets. References use 4,096 spp per half, with two independent halves on each side.
- Fixtures:
  - I1, WL84 coated: test83 iid_1 L2 at poses A and B, iid_0 L2 and hard_1 L1, each with the physical-operator oracle.
  - I2, WL101 Mirror Like: states 0 (A, B) and 1, and the edit 0 → 1.
  - I3, WL101 SSS: states 0 (A, B) and 2, and the edit 0 → 2.
  - I4, WL138 area light: baseline (A, B), light moved and sphere moved, the two edits, and the oracle.
  - I5, WL130B dielectric: Stage 1 bitwise requalification and the S128 state-space rows with the learned, physical and uninformed boundary arms.
  - I6: six sequence-resolved compositions.
- Controls:
  - R0, independent physical camera references: `physical.tagged_camera` for coat and area, and the original pt100 renderer for the WL101 tours;
  - R1, Stage 1, through the I5 requalification;
  - physical light-traced states read through the same camera records (state-space rows).
- Arms: production (R2), Global tail removed, the scale-only generator, the stale state, the oracle, single parts, and physical states.
- Metric: `stats_b.debiased`, relative L2 of luminance over 8 × 8 blocks, unchanged. The verdict uses `three_state` at 0.05; ADEQUATE also needs SE ≤ 0.015; a row with n_eff < 20 is NOT_EVALUABLE.
- Primary rows:
  - fidelity per configuration and pose (surface ROI, total and n ≥ 3 bands);
  - edit (updated and stale);
  - camera reuse at pose B;
  - sequence;
  - dielectric.
- Findings: D1 fidelity; D2 Global tail; D3 training; D4 edit; D5 camera reuse; D6 sequence with oracle attribution; D7 dielectric requalification and split detection; D8 the learned share (descriptive).
- Stops: a failed step is rerun unchanged up to three times; then it is reported and the chain continues. Nothing is changed after any Phase D output exists; amendments are recorded append-only.

### Decisions taken against the brief's goals

- **Pose B (H, camera reuse).** No original camera is modified. Pose B shifts the original camera along its right vector and looks at the original target; field of view, resolution and up vector are unchanged. It is read from the state built for pose A, with zero further state builds. The shifts (0.35 for the WL101 tours, 0.6 for WL138 and WL84) keep the subject in frame and change the visible surface set and directions.
- **Glossy → glossy (I6).** WL101 Mirror Like has one near-mirror group, on one planar panel (r5), and a planar group cannot interact with itself. The glossy → glossy sequence therefore runs on the WL84 coated fixture (sphere and cube to sphere and cube, WL83 learned compiler, with the oracle). The near-mirror → glossy sequence (r5 → sphere) is kept as a secondary row.
- **Edits.** Each edit is one original edit of its fixture: WL101 tour state changes, and the WL138 light and sphere moves. Each rebuilds the geometry-dependent parts in full, with the learned parameters frozen. The stale arm shows whether the comparison can see the update at all (D4 EDIT_NOT_RESOLVED otherwise).
- **I5 in state space.** CoFLO counts one excursion through the glass as one event, while the Mitsuba camera walk counts every interface. Camera bands therefore do not correspond, and S128 is compared in state space against the physical states.
- **The Global tail and the scale-only arm.** D2 and D3 test the n ≥ 3 band with the same delta rule (0.05, and 1.96 × the combined SE). Their effect is a separate reading, not part of the fidelity verdict.

### Verification before the run

- The smoke run and the full-scale probes above.
- The full-scale development runs listed in the implementation section.
- Expected duration of the chain:
  - references about 1 h in their lane, beside about 30 min of sequences, dielectric and requalification;
  - then about 1 h of groups and the two remaining sequences;
  - about 2–2.5 h in all.

## Stage 2 Phase D results: evaluation of the canonical framework (2026-12-22)

### Execution record

- Chain `wl139_phase_d` (Task Scheduler, local RTX 5080), code dc7ef390: START 2026-12-21 14:25:42, DONE 15:50:36. Every step succeeded on attempt 1; no rerun, no FAIL, no stop rule fired.
- Two reference helpers ran beside the lane, with the same reference command and no protocol change: 40d22e1e (`run_phase_d_refs_helper.sh`: sss:2, sss:0@B, sss:0, near:1, near:0@B, near:0) and 115bced6 (`run_phase_d_refs_helper2.sh`: area:sphere_moved). Each rendered its references between 14:57:59 and 15:09:04 and logged `HELPER OK` / `HELPER2 OK` per view.
  - Helper 1 has no `HELPER DONE` line. Its script file was edited while it ran and then restored with `git checkout`, so bash did not reach the final line. All six of its references had already been written, and each was logged OK.
  - When the lane reached those seven views (15:12:11–15:12:22), its skip-if-output-exists rule finished each in 1–2 s. No reference was rendered twice, and no lane reference was replaced.
- The lane order and times: accounting; four sequences (14:25–14:29); dielectric (14:29–14:33); I5 requalification (14:33–14:43); references in the background lane 14:25–15:12; `JOINED references` 15:12:22; near-mirror → glossy and surface → medium → surface sequences (15:12–15:14); groups coat ×3 (15:14–15:18), near (15:18–15:24), sss (15:24–15:35), area (15:35–15:50); score (15:50).
- Outputs: `results/coflo139/phase_d/` (gitignored; `scores.json`, `accounting.json`, references, groups, sequences, dielectric, `run.status`, `logs/`).
- Reviewer package: `evaluation/139/phase_d/` (40-page PDF and HTML, 30 figures, `manifest.json` with sha256), built by `experiments/coflo139/phase_d_report.py` at 099b2c1e and committed as 9158f275. All difference panels share one absolute scale, M = 0.9496 (99.5th percentile of |Δ luminance| over the scored pixels of every difference panel, signed square-root display).

### Frozen findings (scores.json; verdicts as computed, nothing re-scored)

**D1 fidelity, production against R0, surface ROI (primary).**

| configuration | pose | n ≥ 3 eps (SE) | n ≥ 3 | total eps (SE, n_eff) | total |
|---|---|---|---|---|---|
| coat iid_1 | A | 0.0140 (0.0017) | ADEQUATE | 0.0000 (0.0004, 336) | ADEQUATE |
| coat iid_1 | B | 0.0095 (0.0031) | ADEQUATE | 0.0000 (0.0023, 341) | ADEQUATE |
| coat iid_0 | A | 0.0136 (0.0021) | ADEQUATE | 0.0000 (0.0016, 327) | ADEQUATE |
| coat hard_1 | A | 0.0460 (0.0079) | ADEQUATE | 0.0000 (0.0006, 50) | ADEQUATE |
| near:0 | A | 0.0382 (0.0036) | ADEQUATE | 0.0355 (0.0142, 216) | ADEQUATE |
| near:0 | B | 0.0402 (0.0045) | ADEQUATE | 0.0350 (0.0126, 195) | ADEQUATE |
| near:1 | A | 0.0406 (0.0034) | ADEQUATE | 0.0000 (0.0087, 234) | ADEQUATE |
| sss:0 | A | 0.0205 (0.0004) | ADEQUATE | 0.0030 (0.0002, 230) | ADEQUATE |
| sss:0 | B | 0.0199 (0.0005) | ADEQUATE | 0.0029 (0.0002, 213) | ADEQUATE |
| sss:2 | A | 0.0194 (0.0005) | ADEQUATE | 0.0031 (0.0002, 235) | ADEQUATE |
| area:baseline | A | 0.0258 (0.0018) | ADEQUATE | 0.0133 (0.0120, 15) | NOT_EVALUABLE |
| area:baseline | B | 0.0375 (0.0027) | ADEQUATE | 0.0195 (0.0123, 13) | NOT_EVALUABLE |
| area:light_moved | A | 0.0236 (0.0017) | ADEQUATE | 0.0171 (0.0102, 85) | ADEQUATE |
| area:sphere_moved | A | 0.0331 (0.0024) | ADEQUATE | 0.0000 (0.0103, 15) | NOT_EVALUABLE |

- The n ≥ 3 band is ADEQUATE in all 14 configuration/poses. The total band is ADEQUATE in 11 and NOT_EVALUABLE in 3 (area baseline A and B, area sphere moved: n_eff 13–15 < 20).
- Camera-side physical bands (secondary): in those three area rows, n1 has n_eff 10–11 (NOT_EVALUABLE) and n2 has SE 0.024–0.026 (PRECISION_LIMITED).

**D2 Global tail (n ≥ 3, delta = eps(without Global tail) − eps(production)).** GLOBAL_TAIL_HELPS in all 7 rows: near 0.206 / 0.205, sss 0.195 / 0.195, area 0.181 / 0.185 / 0.175 (SE ≤ 0.005). Without the tail the n ≥ 3 energy ratio on the surface ROI is 0.77 (near), 0.78 (sss) and 0.79 (area), against 0.98–1.00 for production; on the sss medium ROI it is 0.50.

**D3 training (delta = eps(scale-only generator) − eps(production)).** TRAINING_HELPS for sss (0.087 / 0.087, SE 0.001). NOT_SHOWN for near (0.003 / 0.004, SE 0.005) and area (0.014 / 0.015 / 0.012, SE 0.002–0.003; below the 0.05 effect size).

**D4 edits.** UPDATE_SUPPORTED for all four edits (the updated n ≥ 3 row is ADEQUATE). Stale arm: EDIT_NOT_RESOLVED for all four on the frozen total-band rule.

| edit | updated n ≥ 3 | stale n ≥ 3 | stale total | total delta (stale − updated) |
|---|---|---|---|---|
| near 0 → 1 | 0.0406 ADEQUATE | 0.0476 ADEQUATE | 0.0000 ADEQUATE | +0.0000 ± 0.0124 |
| sss 0 → 2 | 0.0194 ADEQUATE | 0.0333 ADEQUATE | 0.0049 ADEQUATE | +0.0017 ± 0.0005 |
| area baseline → light moved | 0.0236 ADEQUATE | 0.1997 INADEQUATE | 0.0609 INADEQUATE | +0.0438 ± 0.0115 |
| area baseline → sphere moved | 0.0331 ADEQUATE | 0.0931 INADEQUATE | 0.0000 NOT_EVALUABLE | +0.0000 ± 0.0156 |

**D5 camera reuse (pose B read from the pose-A state, zero further state builds).** REUSE_SUPPORTED for coat iid_1, near:0 and sss:0; NOT_EVALUABLE for area baseline (total band n_eff 13). The pose-B n ≥ 3 row of area baseline is ADEQUATE (0.0375).

**D6 sequence-resolved compositions (state space, against light-traced states).**

| sequence | learned | oracle |
|---|---|---|
| diffuse → glossy (area room) | 0.0069 ADEQUATE | 0.0063 ADEQUATE |
| glossy → diffuse (area room) | 0.0378 ADEQUATE | 0.0328 ADEQUATE |
| coated glossy → coated glossy (WL84 iid_1) | 0.117 ± 0.056, n_eff 26, PRECISION_LIMITED | 0.099 ± 0.060, PRECISION_LIMITED |
| near-mirror → glossy (WL101, secondary) | n_eff 0, NOT_EVALUABLE | — |
| surface → medium → surface (WL101 SSS) | 0.0087 ADEQUATE | — |
| glass transmission → diffuse (S128) | 0.0336 ADEQUATE | 0.0304 ADEQUATE |

**D7 dielectric (I5).** REQUALIFIED: Stage 1 arrays bitwise equal, S128 34/34 and L132 36/36. SPLIT_DETECTED: the learned and physical boundary arms are ADEQUATE on q, Single-flight and explicit b3 (learned 0.0007 / 0.0029 / 0.0015), and the uninformed energy split is INADEQUATE on all three (0.513 / 0.416 / 0.082).

**State-space rows (secondary, the same camera records, no camera-side or reference noise).**
- single ~ phys Y2: ADEQUATE everywhere except near:1 (0.0128 ± 0.0167, PRECISION_LIMITED).
- explicit + learned ~ phys Yh: ADEQUATE (0.011–0.040), except near:1 (0.024 ± 0.015, PRECISION_LIMITED).
- explicit alone ~ phys Yh: INADEQUATE everywhere (0.43–0.47; energy ratio 0.54–0.57).
- explicit + scale-only generator ~ phys Yh: near ADEQUATE (0.0067 and 0.031), sss INADEQUATE (0.225 / 0.223), area INADEQUATE (0.072–0.078).
- single + explicit + learned ~ phys Y2 + Yh: ADEQUATE everywhere (0.000–0.029).
- coat n ≥ 3 ~ phys Y2: production and oracle ADEQUATE (production 0.0065 / 0.0020 / 0.0210).

**Diagnostic arms against R0 and the medium ROI (secondary).**
- The oracle arm (operators compiled from the physical BSDFs; no generator, as frozen) is ADEQUATE on the coat n ≥ 3 band (0.012 / 0.014 / 0.048). It is INADEQUATE on the area n ≥ 3 band (0.206 / 0.207 / 0.207, energy ratio 0.79), at the level of the arm without the Global tail.
- Medium-boundary ROI of the WL101 SSS sphere, production: INADEQUATE in every band (n1 0.188, energy ratio 1.045, n_eff 24; n2 0.099; n ≥ 3 0.104–0.107, energy ratio 0.92–0.93; total 0.106). On this boundary every band, n1 included, is read from the medium's outgoing states. These rows are secondary in the frozen protocol and do not enter D1.

**D8 learned share (descriptive).** The learned part is 20–23% of the n ≥ 3 band (near 0.228 / 0.229, sss 0.206, area 0.201–0.205). The n ≥ 3 band is 4.8–4.9% of the total in the coat scenes, 17% (sss), 28–29% (near), and 28–37% (area).

**Resource accounting (mean of the two halves, RTX 5080).**

| configuration | patches | state GB (host) | state build s | peak GPU GB (torch) | edit-to-frame s |
|---|---|---|---|---|---|
| coat iid_1 / iid_0 / hard_1 | 956 | 2.22 | 5.9–6.9 | 9.1–9.2 | 11.1–14.8 |
| near:0 / near:1 | 1,306 | 12.14 | 41.2 / 41.5 | 10.5 / 10.6 | 47.6 / 48.4 |
| sss:0 / sss:2 | 1,274 | 14.80 | 75.2 / 76.6 | 12.0 / 12.1 | 83.7 / 84.3 |
| area baseline / light / sphere | 608 | 5.65 | 27.4–28.0 | 7.6–7.9 | 31.7–32.5 |

Camera trace 1.6–4.7 s, camera read of the state 0.17–1.98 s per frame. Parameters: generator 886,977 per case; diffuse compiler 149,056; rough-conductor compiler 149,312; medium kernel 128,466; WL130B boundary net 9,858.

### Own assessment (my reading, separate from the frozen verdicts)

- **The three NOT_EVALUABLE totals are about camera-side precision, not about the learned state.** In the area room the total band's n_eff is 13–15, set by the physical n1/n2 estimates at x1/x2 (n1 n_eff 10–11, NEE fireflies visible in the total panels). The n ≥ 3 band of the same rows is ADEQUATE with n_eff 478–562, and the state-space rows (which have no camera-side noise) are ADEQUATE. Neither CoFLO nor its learned parts set this limit; the camera-side spp does.
- **D4 EDIT_NOT_RESOLVED is a property of the rule, read on the total band.**
  - In the area edits the stale state is clearly wrong where the state enters: stale n ≥ 3 is 0.200 (light moved, energy ratio 1.084) and 0.093 (sphere moved), both INADEQUATE, against 0.024 / 0.033 updated.
  - The physical n1/n2, which carry 63–72% of the area image and are always current, dilute this on the total band. Light moved reaches a total delta of 0.044, below the frozen 0.05; sphere moved is not evaluable on the total band.
  - For near and sss the edits change little at n ≥ 3 from the camera's view (stale 0.048 and 0.033, both still ADEQUATE), so these two edits cannot test update against staleness at this resolution.
- **The Global tail is necessary.** Removing it loses 21–23% of the n ≥ 3 energy on the surface ROI in every family and moves every row from ADEQUATE to INADEQUATE. This supports the decision to include it as the CoFLO structure.
- **Training: what it adds depends on the fixture.**
  - It is substantial for sss. Without training the state-space error is 0.22; with it, 0.04.
  - It is moderate for area: 0.07 → 0.011–0.023 in state space. The camera n ≥ 3 delta (0.012–0.015) stays under the 0.05 effect size, so D3 is NOT_SHOWN there.
  - It is not shown for near. There the scale-only generator is already ADEQUATE in state space (0.0067 vs trained 0.0125). Either the near-mirror tail is near the generator's scale prior, or training adds nothing measurable there.
- **The medium boundary itself is the weakest measured part.** On the sss sphere's own pixels production is INADEQUATE from n1 on (0.19, energy +4.5%). That band involves no generator, only the medium kernel's outgoing states. The surface pixels lit through the medium are ADEQUATE (surface ROI and the surface → medium → surface sequence). The medium kernel's own camera-side response is therefore the open item in the SSS family; Phase D does not attribute it further.
- **The oracle on area is not a capacity ceiling.** It has no generator by protocol, so its 0.21 measures only the missing Global tail, not the compilers. On coat, where the n ≥ 3 band is mostly b2/b3, production and oracle agree (0.014 vs 0.012; 0.046 vs 0.048).
- **D6 gaps are about coverage, not failures of the learned arm.**
  - coated glossy → glossy is PRECISION_LIMITED for the oracle too (n_eff 26, sparse light-traced state).
  - near-mirror → glossy has an empty scored ROI (n_eff 0), so no comparison exists for it.
- **Scale and the WL140 gap.** State size is 2.2–14.8 GB at 608–1,306 patches (about 2–12 MB per patch). Linear growth to LR3 (8,051 patches) or BMW27 (19,882 patches) would be about 19–230 GB, depending on the family's per-patch state width (coat 2.3 MB, near 9.3 MB, sss 11.6 MB). This is the gap recorded for the separate WL140 brief; Phase D does not address it.
