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

