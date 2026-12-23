# Worklog 139B — SSS end-to-end transport attribution

> Append-only execution record. Written for the research owner and later agents.

## Authorization and classification (2026-12-23)

- The owner gave the WL139B brief below on 2026-12-23 and named it WL139B. It is a dependent follow-up of WL139A (closed, 70c51f37) and of WL139 Stage 2 Phase D.
- WL139B is a causal attribution batch. Its brief forbids new model development: no medium-kernel or Global-generator training, no capacity or resolution change.
- Machine: LabServer69, RTX 3090 24 GB. Owner order of 2026-12-22 ~23:50: "69번에서 진행 가능하면 거기서 쭉 진행해. 내가 별도로 언급하기 전까지는 계속 그쪽 쓰고 있어."
- WL140 was handed to the peer session "Canonical CoFLO 성능 최적화" on the owner's order (2026-12-23), also on LabServer69. The two batches coordinate before editing `coflo/transport/medium.py`, the Global generator or the state representation, and they share the 3090.
- Branch `ecro_lr3_adapter`, starting at 70c51f37 (= origin). Raw output: local `results/coflo139b/` and 69 `~/rest_coflo139a/repo/results/coflo139b/` (the WL139A staged copy, which holds the WL139 sss inputs). Reviewer artifacts: `evaluation/139B/`.

## Brief (owner, 2026-12-23, verbatim)

```
WL139B — SSS End-to-End Transport Attribution

DIRECTION

Continue from the findings of WL139A.

Investigate the remaining SSS rendering artifacts by composing the improved
Medium Response throughout the canonical CoFLO transport pipeline.

This is a causal attribution batch, not a new model-development batch.


PURPOSE

WL139A substantially improved the isolated n=1 medium response:

- WL139 production: eps 0.188
- WL139A v2 per-address product: eps 0.026
- Physical walks from the same functional incident state: eps 0.018

However, its final rendered images retained substantial patch-ring and
bin-wedge artifacts because n=2 and n>=3 remained unchanged from WL139.

We need to determine whether the remaining artifacts originate from:

- The original Medium Response applied at higher transport orders.
- Errors propagated into the medium's incident field.
- Global Generator approximation or its medium-response training proxy.
- Path-order ownership and truncation.
- Other limitations of the current functional composition.


CENTRAL INTENT

Can the existing canonical CoFLO functional representation produce
visually faithful SSS when the improved medium response is composed
throughout the complete transport pipeline?

Determine whether the remaining problem belongs to the Medium Operator
or to another architectural component before attempting further learning
or optimization.


1. CURRENT STATE & SOURCES

Read:

- Architecture.md and the relevant canonical architecture documents.
- WL139 Phase D.
- WL139A, including its corrected Stage 1 attribution, Stage 2
  development results and close-out.
- evaluation/139A/dev_stage2/
- Canonical medium transport, composition and Global Generator interfaces.

Important established observations:

- The current lattice carries sufficient incident information for
  accurate physical n=1 medium transport in the evaluated scene.
- The original WL139 Medium Operator compresses the incident distribution
  and generates entry-independent within-address exit profiles.
- WL139A demonstrated the importance of retaining the joint spatial
  and angular incident distribution.
- The v2 per-address product candidate substantially improved n=1.
- The WL139A total images were partial substitutions, not complete
  recompositions with the improved operator.
- WL139A did not qualify its new candidate as canonical.
- The Global Generator's medium training proxy was not updated.
- Medium-first camera readout has a known order-D truncation issue.

Do not treat the WL139A close-out as evidence that its improved medium
response failed when used throughout the transport pipeline.


2. SCOPE & INVARIANTS

Preserve:

- Canonical CoFLO as the architectural foundation.
- Existing functional incident and outgoing lattice definitions.
- Scene geometry, materials, illumination and camera configurations.
- Original WL139 and WL139A checkpoints and historical evidence.
- Existing external geometric coupling semantics.
- Existing surface operators and Global Generator weights.
- Path ownership, except for explicitly identified truncation controls.

Change ONLY:

- The Medium Response selected for controlled diagnostic compositions.
- The diagnostic instrumentation required to attribute the errors.
- Explicit, isolated path-order controls.

Do NOT tune:

- Patch size or angular resolution.
- Spatial or angular lattice resolution.
- Material parameters.
- Network capacity or architecture.
- Training duration.
- Evaluation exposure, ROI or metric parameters.


3. TASK & AGENT DISCRETION

Stage A — Establish comparable transport contributions

Use sss:0 pose A as the primary diagnostic configuration.

Recover or reproduce the WL139 production decomposition:

- n=1
- n=2
- n>=3
- Total

Preserve the original band ownership and establish which intermediate
functional incident and outgoing states feed each camera contribution.

Reuse existing results wherever their provenance and semantics permit.

Confirm where Medium Response is invoked during explicit composition,
Global transport and medium-first camera readout.

Distinguish actual runtime behavior from the intended architecture.


Stage B — Attribute the terminal Medium Response error

For each relevant transport contribution, hold its incident state fixed
and evaluate the response using:

B0: Original WL139 Medium Operator.

B1: WL139A v2 kernel with per-address product deposit.

B2: Physical medium transport projected onto the same outgoing lattice.

The physical arm is a diagnostic oracle, not a production fallback.

Where the operator is invoked multiple times, isolate the final
medium-response application contributing to the selected output.

Compare the resulting functional outgoing fields and rendered bands.

This stage should establish how much error can be removed by correcting
the Medium Response alone, without correcting its incoming field.


Stage C — Complete transport recomposition

Perform complete compositions with:

C0: Original WL139 production path.

C1: Improved v2 per-address product Medium Response at every applicable
    medium interaction in the composed transport.

C2: Physical Medium Response throughout the same composition,
    preserving the external functional transport and camera readout.

For C1 and C2:

- Recompute dependent incident and outgoing states.
- Do not retain stale WL139 higher-order contributions.
- Do not merely replace n=1 in the original final image.
- Do not bypass the functional representation.
- Do not replace the entire CoFLO renderer with a path tracer.

Keep the existing Global Generator frozen for causal attribution.

Where changing the Medium Response would invalidate a Global Generator
input or training assumption, retain the original generated incident
field as an explicitly labelled diagnostic control.

If an additional composition using the normal frozen-weight generator
application is needed, report it separately.

Compare terminal-only substitution against complete recomposition.

This distinction is necessary to identify errors propagated from
earlier medium interactions.


Stage D — Separate Global and path-order limitations

If substantial n>=3 error remains under the physical-medium control,
determine whether it originates from the generated incident field
or the medium response.

Compare, where applicable:

- Original Global-generated incident field.
- Physical order-resolved incident field represented on the same lattice.
- Original and corrected medium responses applied to those fields.

Keep the order support matched when comparing these mechanisms.

Separately evaluate the known missing order-D contribution.

Do not simultaneously change the medium response and include additional
path orders without reporting their independent effects.

Determine whether the remaining issue is consistent with:

1. Medium-response approximation.
2. Propagated incident-field error.
3. Global Generator approximation.
4. Medium training-proxy inconsistency.
5. Path-order truncation.
6. A demonstrated representation or readout limitation.

If the current evidence cannot distinguish two causes, state that
explicitly instead of assigning an unsupported causal verdict.


Stage E — Secondary confirmation

If the primary configuration provides interpretable attribution,
confirm the principal finding in one additional existing SSS
configuration or camera pose.

Do not expand to a broad scene matrix or begin WL140.


4. EXPERIMENT & CONTROLS

Central comparison matrix:

                          Fixed incoming      Full
Medium response           state               composition

WL139 original            Required            Required
WL139A v2 product         Required            Required
Physical medium           Required            Required

Use this matrix to separate terminal-response errors from accumulated
transport errors.

A physical response operating on an inaccurate generated incident
field is not an all-physical reference.

An all-physical medium response composed with the existing functional
coupling is not equivalent to bypassing CoFLO with R0.

Maintain these distinctions in the experiment labels.

Use identical physical source conditions and camera records.

Use matched sampling and common random inputs where meaningful.
Report stochastic variability and the actual comparison precision.

Use inexpensive diagnostic runs when sufficient for attribution.
Reserve the full historical sampling budget for the decisive comparison
where necessary.

Avoid unnecessary repeated high-budget rendering.


5. EVIDENCE & EVALUATION

Required visual evidence:

1. Reference R0.
2. Original WL139 production.
3. WL139A n1-only substitution, as a historical diagnostic control.
4. Fully recomposed v2 candidate.
5. Fully recomposed physical-medium oracle.

For each applicable arm, provide:

- n=1 image
- n=2 image
- n>=3 image
- Total image
- Signed error maps against the appropriate reference

Provide the full frame and a consistently cropped medium ROI.

Use identical exposure and error-map scales for comparable images.

Every reported image-space score must have its corresponding rendered
image available for review.

Include spatial visualizations of the residual patch-ring and
bin-wedge artifacts.

Where useful, visualize the incident and outgoing functional fields
on representative affected patches and addresses.

Required quantitative evidence:

- Existing WL139 image-space metrics by transport band.
- RGB energy accounting.
- Medium ROI.
- Sphere-floor contact ROI.
- Relevant surrounding-surface transport fidelity.
- Functional-state error sufficient to support the causal attribution.

Report runtime and memory costs of the diagnostic candidates, but do not
treat this as a performance-optimization experiment.

Do not interpret a low debiased error alone as adequate visual fidelity.

The central evaluation is whether the structured artifacts disappear
when the suspected mechanism is replaced.


6. STOP CONDITIONS & DO NOT

DO NOT:

- Train another Medium Kernel.
- Retrain the Global Generator during this batch.
- Perform architecture or capacity sweeps.
- Increase patch or angular resolution.
- Introduce sphere-specific or scene-specific correction paths.
- Hide learned-response errors behind a physical production fallback.
- Substitute physical reference images for CoFLO-generated images.
- Run unnecessary bitwise comparisons.
- Begin WL140 or another unapproved successor.

If the physical-medium oracle still produces substantial structured
artifacts, stop attempting to improve the learned Medium Response.

Instead, complete the bounded attribution of the remaining error.

If the improved v2 operator is incompatible with an existing
composition interface, do not redesign that interface merely to make
the diagnostic succeed.

Report the incompatibility and its architectural implications.


7. TESTING & REPRODUCIBILITY

Use focused checks for:

- Incident and outgoing state semantics.
- Functional address correspondence.
- Energy and path ownership.
- Correct invocation of the selected medium response.
- Invalidation and recomputation of dependent states.
- Absence of stale higher-order contributions in complete compositions.

Numerical comparisons should use meaningful floating-point tolerance,
statistical uncertainty and physical invariants.

Bitwise equality is not a requirement for this batch.

Full historical regression is not required because this batch does not
authorize canonical adoption of the candidate.

Record the exact code revision, checkpoint provenance, environment,
sampling configuration and output paths.


8. WORKLOG & LIVING DOCUMENTS

Create an append-only WL139B worklog.

Preserve all WL139 and WL139A findings, including negative results.

Document:

- Which states were retained or recomputed for every arm.
- Where each medium response was invoked.
- Which generator inputs and weights were held fixed.
- Path-order support of each comparison.
- Diagnostic limitations and unresolved confounds.

Create a reviewer package containing the actual rendered images,
difference maps and associated quantitative scores.

Do not promote the v2 operator to canonical architecture based solely
on these diagnostic results.

Do not change the central architectural contract without an owner
decision.


9. FINAL REPORT

Separate:

Implementation Fact
Measurement
Visual Observation
Causal Interpretation
Unresolved Question
Architecture Verdict
Reproducibility

Explicitly answer:

- Does complete v2 composition remove the remaining patch artifacts?
- Does the physical-medium oracle remove them?
- Which transport bands remain problematic?
- If physical medium transport is insufficient, where does the
  remaining error enter the composed pipeline?
- Is the existing Functional Representation sufficient for the
  evaluated SSS configuration?
- What limitations remain unverified?

Do not automatically declare success from an improved n1 metric.


COMPLETION CONDITION

This batch is complete when we can answer:

"Can faithful SSS rendering be obtained within the current CoFLO
functional representation by correcting the Medium Response, or does
the remaining error originate from another architectural component?"

A valid negative result is an acceptable completion.

Do not proceed to further training, architectural redesign or
performance optimization without the owner's decision.
```

## Stage A — production decomposition and medium invocations (2026-12-23, from code and Phase D records)

### Runtime composition (`coflo/transport/compose.py: coflo_response`, as built by `SceneState.build` in Phase D)

R(x, k) = surface responses `apply_response(x, operators, spatial)` plus every domain operator applied to x (`_respond`; for sss the one medium operator M). The medium seed is `seed + 7k`. There are five medium applications per production build:

| step | state | medium application | lattice |
|---|---|---|---|
| 1 | q = R(s, 1); s = source state (`_source`, physical light emission into the carrier) | M #1 on s | s 7 × 7 → q 5 × 11 |
| 2 | single = R(E1, 2); E1 = C q (`_couple`, seed + 101) | M #2 on E1 | |
| 3 | SE = R(E, 3); E = generator(geometry, s) (`global_incident`) | M #3 on the generated incident field E | |
| 4 | learned = R(C SE, 4) (coupling seed + 303) | M #4 | |
| 5 | explicit = R(C single, 5) (coupling seed + 202) | M #5 | |

- The generator input is the source state s and the patch geometry. s does not depend on M, so E is the same for every medium arm built from the same source seed.
- The generator was trained (Phase C) through the differentiable proxy `scattered_rows` + `ballistic_matrix`. This is the address-level WL139 kernel with the expected ballistic matrix, not the production sampled operator.
- The WL139 medium operator (`MediumOperator`) uses the state interface (no `interface = "rays"`). The coupling therefore treats the medium boundary like any carrier surface.

### Camera bands (`experiments/coflo139/phase_d.py: camera_bands`, `TransportCamera`)

- n = 1: L1 (physical next-event estimate at a surface x1) + q read at x1 on the medium boundary.
- n = 2: L2 (physical, at x2) + q read at x2 on the medium boundary (`medium_only`) + single read at x1 on the medium.
- n ≥ 3: single + explicit + learned read at x2 (the H reading), plus explicit + learned read at x1 on the medium.
- Medium-first pixels therefore read every band from medium outgoing states:
  - q (M #1) for n = 1;
  - single (M #2) for n = 2;
  - explicit (M #5) and learned (M #4, fed by M #3) for n ≥ 3.
- Surface pixels see the medium through x2: q at x2 (n = 2) and single / explicit / learned at x2 (n ≥ 3).
- Order support at medium-first pixels: q = b1, single = b2, explicit = b3, learned ≈ b4 … b(D−1) with D = 6. R0 (pt100, D = 6) includes event 6 there, so the camera's n ≥ 3 band at medium-first pixels lacks b6 (the declared order-D truncation).

### Existing results reused

- Phase D sss:0 groups (`results/coflo139/phase_d/groups/sss/sss_0_h{0,1}.npz`): `prod@A` bands, `part_single/explicit/learned@A` (H readings at x2), `part_explicit_orders@A`, `phys_Y2@A`, `phys_Yh@A`, medium / surface ROIs.
- The R0 bands: `reference/sss_0_R0.npz`.
- WL139A diag (`results/coflo139a/diag_medium/`): physical b1 (`phys_q`), physical b6 (`phys_b6`), Y2, Yh at x1.

### Plan for Stages B and C (agent's implementation choices)

- One diagnostic composition script, `experiments/coflo139b/compose139b.py`. It replicates `coflo_response` step by step with the same seeds and the same coupling, and selects the medium operator per application.
- The Phase D sss:0 production seeds are used (coflo base 2392011 + 100000 per half; build seed + 50; camera seed + 77), so C0 is a re-run of the Phase D production on LabServer69 (reproduction check of the decomposition). All arms share the source state, the generated field E, the coupling seeds, the medium seeds and the camera records (common random inputs).
- Medium operators:
  - B0 / C0: the WL139 `MediumOperator` (frozen `sss_kernel.pt`).
  - B1 / C1: `AtomMediumOperator(address_product=True)` with the WL139A v2 kernel (`results/coflo139a/atom_v2/atom_kernel.pt`, unchanged).
  - B2 / C2: a diagnostic physical medium operator (`experiments/coflo139b/`, not in `coflo/`). It draws the same atoms from the incident state as the atom operator, runs the physical medium walk (`coflo.physical.tracing.medium_walk`) for the scattered exits and deposits them on the outgoing lattice (`FunctionalField.add`). It uses the atom operator's sampled ballistic term. The ballistic term of B1 / C1 / B2 / C2 is therefore identical and sampled; B0 / C0 keep the WL139 sampled ballistic.
- Terminal arms B1 / B2: the C0 chain with only the last medium application of each read state replaced (q: M #1; single: M #2 on the C0 E1; explicit: M #5 on the C0 C single; learned: M #4 on the C0 C SE, with M #3 left WL139). The surface part of each response is computed once and shared.
- Complete arms C1 / C2: every medium application replaced and every dependent state recomputed.
- The Global generator weights and its input stay fixed. E is the normal frozen-weight generator application, the same in all arms because its input does not depend on M. Its training assumption (the WL139 proxy) is a declared confound for C1 / C2's learned part.
- The WL139A n1-only substitution (historical control) is the C0 chain with only q replaced at its x1 reading. It is rebuilt from the same records.

## Implementation and focused checks (2026-12-23)

- Scripts (all under `experiments/coflo139b/`; nothing is added to `coflo/`):
  - `compose139b.py`: the compositions and the physical diagnostic medium operator;
  - `rois139b.py`: the contact ROI;
  - `analyze139b.py`: bands, scores, energy, functional-state errors and the package;
  - chains `chain139b_main.sh` and `chain139b_rois.sh`.
- Staged copy on LabServer69: `~/rest_coflo139a/repo` (code of 70c51f37 for `coflo/`; WL139 sss inputs sha256-checked under WL139A). Env: `~/NeuralShaderDemo/external/8dna26/.venv` (Mitsuba 3.5.1, Dr.Jit 0.4.6, torch 2.3.1), RTX 3090.
- Contact ROI: floor pixels whose first hits all lie within 0.18 of the sphere centre in the floor plane. This is the WL112 / WL113 "near" region (`experiments/ecro_sss112/common112.py: masks`), applied to this fixture's floor and sphere.
- Smoke (2 launches × 262,144 packets, 4 spp, half 0, `results/coflo139b/smoke/`):
  - Invocation: M0 was called 10 times, M1 9 and M2 9. The steps and seeds were as designed: C0 at steps 1, 2, 5, 3, 4; B1 / B2 terminals at steps 1, 2, 5, 4; C1 / C2 at all five; the C0 check chain at all five.
  - Recomputation and staleness: a second complete chain with the WL139 operator (`C0check`), built by the same code path as C1 / C2, reproduces C0 at every read within 1e-6 absolute (float accumulation order).
  - As expected, B1 / B2 q equal C1 / C2 q (step 1 is both terminal and first).
  - Peak torch memory was 17.7 GB. Doing the terminal arms on copies first and C0 in place saves one outgoing state (3 GB).
- Full-scale cost (half 0, 3090):
  - per medium application: M1 (v2 product) 78 s, M2 (physical walks, same atoms) 13 s, M0 (WL139) 5–6 s;
  - peak torch memory 16.5 GB (20.1 GB reserved by the process).
- Full-scale half timings (s): source + generator 7.2; C0 + B arms 427 / 451; C1 425 / 431; C2 100 / 100 (halves 0 / 1). Calls per half: M0 5 (5.5 s each), M1 9 (79–81 s), M2 9 (13–14 s).

## Stages B and C — results, sss:0 pose A (2026-12-23)

### Run

- Chain `experiments/coflo139b/chain139b_main.sh` on LabServer69, 01:18–01:51 (69 clock), exit 0. Raw: 69 `~/rest_coflo139a/repo/results/coflo139b/main/`, copied to local `results/coflo139b/main/` (reads, fields, records, logs, gpu.csv).
- Budget: the Phase D budget, 32 launches × 4,194,304 packets and 64 spp per half, two halves.
- Contact ROI: `rois139b.py` on 69, 218 pixels.
  - The first version took every floor pixel within 0.18 and gave 283 pixels.
  - Some of those pixels had sphere-silhouette rays inside the pixel: their n1 contact energy differed by arm (C0 1.47, C2 0.63).
  - The ROI now excludes a 1-pixel dilation of the pixels where any ray hits the medium. Only the 218-pixel mask is used below.
- Package: `evaluation/139B/main/` (built by `analyze139b.py`; HTML + PDF, manifest with sha256 of sources and files). It holds:
  - per band: R0, Phase D, C0, n1-only, B1, B2, C1, C2 with signed error maps;
  - the full frame;
  - the residual structure;
  - the order-D control.
  - Error scale: one absolute scale M = 0.727 (luminance, sqrt display).

### Measurement — medium ROI (debiased rel-L2 ± SE; luminance energy ratio E; three-state at 0.05)

| arm | n = 1 | n = 2 | n ≥ 3 | total |
|---|---|---|---|---|
| PD (WL139 Phase D, original run) | 0.188 ± 0.017, E 1.044 | 0.099 ± 0.007, E 1.033 | 0.104 ± 0.003, E 0.926 | 0.107 ± 0.006, E 0.988 |
| C0 (re-run on 69) | 0.188 ± 0.017, E 1.044 | 0.099 ± 0.007, E 1.034 | 0.102 ± 0.003, E 0.927 | 0.106 ± 0.006, E 0.989 |
| N1 (n1-only substitution) | 0.026 ± 0.003, E 1.001 | 0.099 (= C0) | 0.102 (= C0) | 0.064 ± 0.004, E 0.980 |
| B1 (terminal v2 product) | 0.026 ± 0.003 | 0.016 ± 0.003, E 1.001 | 0.095 ± 0.002, E 0.909 | 0.039 ± 0.002, E 0.960 |
| B2 (terminal physical) | 0.027 ± 0.004 | 0.015 ± 0.006, E 1.003 | 0.091 ± 0.002, E 0.914 | 0.037 ± 0.002, E 0.963 |
| C1 (v2 product everywhere) | 0.026 ± 0.003 | 0.019 ± 0.003, E 0.998 | 0.098 ± 0.002, E 0.907 | 0.041 ± 0.002, E 0.959 |
| C2 (physical medium everywhere) | 0.027 ± 0.004 | 0.027 ± 0.004, E 1.006 | 0.093 ± 0.002, E 0.911 | 0.038 ± 0.002, E 0.963 |

- Three-state verdicts:
  - PD / C0: INADEQUATE in every band.
  - N1: n1 ADEQUATE, the others INADEQUATE.
  - B1 / B2 / C1 / C2: n1, n2 and total ADEQUATE; n ≥ 3 INADEQUATE.
- RGB channel energies differ from the luminance ratio by ≤ 0.004 in every row (scores.json `rgb`).
- C0 reproduces the Phase D production: every band within 0.002, which is inside the SE.

### Measurement — order-D truncation control (medium ROI)

- R0 (pt100, D = 6) contains event 6 at medium-first pixels. The camera's n ≥ 3 band does not contain it there (Stage A).
- The physical b6 state comes from the WL139A diagnostic (`results/coflo139a/diag_medium/sss_0_h{0,1}.npz`, `phys_b6`):
  - it is a physical light-traced event-6 state on the same lattice, read at x1 through a camera with other records;
  - it is not a CoFLO output.
- It is added to each arm only to separate the declared truncation. The medium response and the path order are reported separately: rows without b6 above, with b6 here.

| arm | n ≥ 3 + b6 | total + b6 |
|---|---|---|
| C0 | 0.063 ± 0.004, E 1.014 (INADEQUATE) | 0.104 ± 0.007, E 1.027 (INADEQUATE) |
| C1 | 0.028 ± 0.003, E 0.994 (ADEQUATE) | 0.020 ± 0.002, E 0.997 (ADEQUATE) |
| C2 | 0.025 ± 0.003, E 0.998 (ADEQUATE) | 0.020 ± 0.002, E 1.001 (ADEQUATE) |

### Measurement — contact ROI (218 pixels) and surface ROI

- Contact ROI. The rows are NOT_EVALUABLE under the frozen rule (SE ≥ 0.012, few effective samples) and are reported as estimates. No n = 1 row: no contact pixel is medium-first.

| arm | n = 2 | n ≥ 3 | total |
|---|---|---|---|
| PD / C0 / N1 | 0.058 ± 0.035, E 1.022 | 0.179 ± 0.045, E 1.152 | 0.154 ± 0.043, E 1.129 |
| B1 | 0.052 ± 0.035, E 0.987 | 0.060 ± 0.012, E 1.061 | 0.046 ± 0.016, E 1.048 |
| B2 | 0.048 ± 0.034, E 0.992 | 0.059 ± 0.012, E 1.061 | 0.045 ± 0.017, E 1.049 |
| C1 | 0.052 ± 0.035, E 0.987 | 0.058 ± 0.012, E 1.059 | 0.045 ± 0.016, E 1.046 |
| C2 | 0.048 ± 0.034, E 0.992 | 0.057 ± 0.012, E 1.058 | 0.044 ± 0.016, E 1.046 |

- Surface ROI. Every arm is ADEQUATE in every band and changes by at most 0.001 between arms:
  - n1 0.0001;
  - n2 0.0068 (C0) / 0.0064 (the others);
  - n ≥ 3 0.0204 (C0) / 0.0196–0.0197 (the others), E 0.984 in every arm;
  - total 0.0028–0.0030.

### Measurement — functional states on the medium boundary (relative L2 against C2, mean of two halves)

The reference is the C2 state: the physical medium response composed through the same coupling, seeds and atoms. The noise floor is C2 half 0 against C2 half 1, which have independent seeds.

| state | component | C0 | B1 | C1 | C2 noise floor |
|---|---|---|---|---|---|
| q | total / spatial / angular | 0.050 / 0.142 / 0.063 | 0.012 / 0.023 / 0.028 | = B1 | 0.006 / 0.017 / 0.036 |
| single | total / spatial / angular | 0.023 / 0.084 / 0.055 | 0.011 / 0.023 / 0.040 | 0.011 / 0.023 / 0.040 | 0.009 / 0.024 / 0.052 |
| explicit | total / spatial / angular | 0.018 / 0.060 / 0.055 | 0.012 / 0.025 / 0.044 | 0.011 / 0.024 / 0.043 | 0.010 / 0.026 / 0.057 |
| learned | total / spatial / angular | 0.016 / 0.046 / 0.054 | 0.011 / 0.024 / 0.045 | 0.011 / 0.024 / 0.044 | 0.010 / 0.027 / 0.059 |
| SE (M #3 on E) | total / spatial / angular | 0.014 / 0.044 / 0.052 | — | — | — |

- B2's q equals C2's q, so it scores 0 by construction (step 1 is both terminal and first).
- The C1 and B1 states of single, explicit and learned lie at C2's own half-to-half spread.

### Visual observation (package figures, one scale)

- C0 and Phase D show the patch-ring and bin-wedge structure in n = 2, n ≥ 3 and total:
  - concentric rings at patch-row boundaries, with alternating sign near the top limb;
  - radial wedges around the view axis.
  - The n1-only substitution keeps the n = 2 and n ≥ 3 structure unchanged and therefore keeps it in the total.
- B1, B2, C1 and C2 remove the rings and wedges from n = 2 and n ≥ 3. What remains differs by arm:
  - C1 / B1, n ≥ 3: a nearly uniform negative residual over the sphere. Patch boundaries near the top limb are faintly visible. There is a small positive spot at the sphere centre.
  - C2 / B2: in addition, a blotchy pattern at the scale of the outgoing lattice. The physical-walk operator deposits one walk exit per atom draw, so this is its Monte Carlo noise. It is not a structured ring or wedge.
- With b6 added:
  - C1 and C2 n ≥ 3 and total show no uniform negative residual.
  - The remaining texture follows the b6 image's own Monte Carlo blotches and a seam visible in the b6 estimate.
  - C0 + b6 keeps its rings and wedges.
- Seen in every arm, including C0, and therefore not from the medium response:
  - A thin dark arc on the floor, at the boundary of the sphere's large floor shadow. It is visible in n = 2 and in the total.
  - Pixel-scale noise on the surfaces, from the camera at 64 spp per half.

### Agent's own reading (labelled; not a frozen verdict)

- The rings and wedges at medium pixels come from the WL139 medium response applied at the terminal step of each read state:
  - B1 / B2 remove them with the C0 incident fields;
  - in n = 2, B1 0.016 vs C1 0.019 and B2 0.015 vs C2 0.027 (the C2 figure includes the physical-walk noise);
  - in n ≥ 3, B1 0.095 vs C1 0.098.
  - So little error is propagated from earlier WL139 medium applications through the incident fields.
- With the v2 product or the physical medium, the n ≥ 3 deficit of about 9 % at medium pixels has the size and the uniform shape of the missing event-6 share. Adding the physical b6 removes it (0.093 → 0.025, E 0.911 → 0.998 under C2). This is the declared order-D truncation of the camera readout, not a medium-response or generator error at this precision.
- The frozen generator's incident field E is the same in every arm. Under the corrected medium responses, n ≥ 3 + b6 is ADEQUATE (C1 0.028, C2 0.025). A generator or training-proxy error therefore is not resolved above about 0.025 at the medium ROI; the control (b6 noise, SE 0.003) cannot resolve anything smaller.
- The contact ROI keeps an n ≥ 3 energy excess of about 6 % (E 1.06) in B1, B2, C1 and C2 alike. Because it is the same under the physical medium, it would not come from the medium response. These rows are NOT_EVALUABLE and stay an open estimate. The evidence here cannot separate the Global generator, the coupling and contact-region sampling noise.

### Stage D scope decision (agent's choice under "decide by brief goals")

- The brief's condition is "substantial n ≥ 3 error remains under the physical-medium control".
- Under C2 the raw n ≥ 3 is 0.093 (INADEQUATE). Its separately evaluated part, the known missing order-D contribution, accounts for it: n ≥ 3 + b6 is 0.025 (ADEQUATE), and no structured artifact remains.
- At the medium ROI, therefore, no substantial n ≥ 3 error remains beyond the truncation. The generator-vs-physical-incident comparison of Stage D was not run for it.
- The b6 control above is the separate evaluation of the order-D contribution that the brief requires.
- The contact-ROI excess is recorded as unresolved (above). Resolving it would need a larger contact sample budget and is not part of this batch's decisive comparison.

## Stage E — secondary confirmation, sss:2 pose A (2026-12-23; launched)

- Configuration: sss:2, the second configuration of the Phase D sss group (configuration index 1: seeds + 11, camera seed + 1000). Phase D production (`groups/sss/sss_2_h*.npz`) and R0 (`reference/sss_2_R0.npz`) exist for it.
- Arms: C0, C1, C2. The terminal arms are not repeated. Stage C on sss:0 showed terminal and complete substitution within 0.003 in n = 2 and n ≥ 3 for the v2 product; the principal finding to confirm concerns the complete recompositions and the truncation.
- Truncation control: `compose139b.py b6=1` traces the physical event-6 state on the same lattice (`probe_states`, seed = build seed + 916) and reads it at x1 with the run's own camera records.
- `analyze139b.py` gained:
  - the arms present in a run;
  - b6 from the run's reads when present;
  - an optional fixed error scale;
  - the rendered order-D control figure (also added to the sss:0 package).
- Chain `experiments/coflo139b/chain139b_stageE.sh` on LabServer69, started 02:00 (69 clock):
  - smoke: half 0, 2 launches × 262,144 packets, 4 spp, `results/coflo139b/stageE_smoke`;
  - numeric gate: every C0 / C1 / C2 read and the b6 read present and finite; b6 > 0; 15 medium calls;
  - Phase D budget, halves 0 and 1;
  - contact ROI.
- Smoke result: passed at 02:01. All reads were present and finite, b6 sum 2006.9, 15 calls (M0 / M1 / M2 5 each), peak 11.8 GB. The calls used the step seeds of configuration index 1.
- The 69 copy keeps the code of 70c51f37 for `coflo/`; only `experiments/coflo139b/` scripts were updated there. The local `coflo/` is under WL140 edits by the peer session and was not synced.

## Stage E — results, sss:2 pose A (2026-12-23)

### Run

- Chain exit 0 at 02:22:49 (69 clock):
  - half 0 02:01–02:11, half 1 02:11–02:22;
  - contact ROI 218 pixels (the same sphere, floor and camera as sss:0).
- The WL140 HOLD that this session set at 02:08 was released by `release_hold.sh` at 02:22:59. The peer session was told before and after.
- Raw: 69 `~/rest_coflo139a/repo/results/coflo139b/stageE/` and `stageE_smoke/`, copied to local `results/coflo139b/stageE/` and `stageE_smoke/`. The sha256 of the reads and fields files match between 69 and local.
- Seeds:
  - coflo 2392011 / 2492011;
  - build 2392072 / 2492072;
  - camera 2393088 / 2493088 (halves 0 / 1).
- Per half (s): source + generator 7.3; C0 61; C1 427–431; C2 100; physical b6 40. Peak torch memory 13.6 GB.
- Package: `evaluation/139B/stageE/`, on the same absolute error scale as `evaluation/139B/main/` (M = 0.727, fixed).
- What sss:2 changes against sss:0 (R0 identities): only the placement and yaw of the two boxes (state 2 of the V_SSS_TOUR workload).
  - The sphere, the medium, the light and camera pose A are the same.
  - The configuration's seeds are independent of sss:0's.
  - The confirmation therefore covers a changed surrounding illumination and new random inputs, not a changed medium geometry or view.

### Measurement — medium ROI

| arm | n = 1 | n = 2 | n ≥ 3 | total |
|---|---|---|---|---|
| PD (Phase D) | 0.188 ± 0.017, E 1.044 | 0.098 ± 0.007, E 1.036 | 0.105 ± 0.003, E 0.925 | 0.106 ± 0.006, E 0.988 |
| C0 (re-run) | 0.188 ± 0.017, E 1.044 | 0.100 ± 0.007, E 1.033 | 0.104 ± 0.003, E 0.925 | 0.107 ± 0.006, E 0.987 |
| N1 (n1-only) | 0.026 ± 0.003, E 1.000 | = C0 | = C0 | 0.065 ± 0.004, E 0.978 |
| C1 (v2 product everywhere) | 0.026 ± 0.003, E 1.000 | 0.019 ± 0.003, E 1.000 | 0.101 ± 0.001, E 0.904 | 0.041 ± 0.002, E 0.957 |
| C2 (physical everywhere) | 0.017 ± 0.004, E 1.004 | 0.018 ± 0.006, E 1.005 | 0.094 ± 0.002, E 0.910 | 0.036 ± 0.001, E 0.963 |

Order-D control. The physical b6 state was traced in the same run and read with the same camera records.

| arm | n ≥ 3 + b6 | total + b6 |
|---|---|---|
| C0 | 0.062 ± 0.004, E 1.010 (INADEQUATE) | 0.105 ± 0.006, E 1.025 (INADEQUATE) |
| C1 | 0.029 ± 0.003, E 0.989 (ADEQUATE) | 0.018 ± 0.001, E 0.995 (ADEQUATE) |
| C2 | 0.023 ± 0.003, E 0.996 (ADEQUATE) | 0.013 ± 0.002, E 1.001 (ADEQUATE) |

- Contact ROI (NOT_EVALUABLE, estimates):
  - PD / C0: n ≥ 3 0.177 / 0.176, E 1.151; total 0.153, E 1.132.
  - C1: n ≥ 3 0.059 ± 0.009, E 1.057; total 0.054, E 1.049.
  - C2: n ≥ 3 0.058 ± 0.009, E 1.056; total 0.054, E 1.050.
- Surface ROI: ADEQUATE in every arm and band. n ≥ 3 is 0.0195 (C0) and 0.0185 (C1 / C2), E 0.985 in every arm.
- Functional states against C2 (total component):

| state | C0 | C1 | C2 half spread |
|---|---|---|---|
| q | 0.050 | 0.012 | 0.007 |
| single | 0.023 | 0.010 | 0.009 |
| explicit | 0.018 | 0.011 | 0.010 |
| learned | 0.016 | 0.011 | 0.010 |
| SE | 0.014 | — | — |

### Visual observation

- C0 and Phase D show the same patch-ring and bin-wedge structure as on sss:0. The n1-only substitution keeps it.
- C1 and C2 remove it. What remains:
  - C1 / C2: a near-uniform negative residual in n ≥ 3, with faint patch boundaries near the top limb in C1;
  - C2 only: the blotchy physical-walk noise.
- With the same-record b6 added, C1 and C2 lose the uniform deficit. Only the b6 estimate's own Monte Carlo texture and its vertical seam remain.
- The floor shadow-boundary arc again appears in every arm, C0 included.

## Final report (2026-12-23)

### Implementation Fact

- Every composition used the canonical CoFLO functional pipeline: source state, the five medium applications of `coflo_response`, the functional coupling, the frozen Global generator applied normally, and the transport camera. It replicates `coflo/transport/compose.py: coflo_response` step by step with the Phase D seeds, in `experiments/coflo139b/compose139b.py`.
- The medium operator was selected per application:
  - M0 = WL139 `MediumOperator` (`sss_kernel.pt`);
  - M1 = WL139A v2 `AtomMediumOperator(address_product=True)` (`atom_v2/atom_kernel.pt`);
  - M2 = a diagnostic physical-walk operator with the same atom draws and the atom operator's sampled ballistic term.
- Arms and the states each arm recomputed:
  - C0: everything WL139.
  - B1 / B2: only the final medium application of each read state (q #1, single #2, explicit #5, learned #4), on the C0 incident fields.
  - C1 / C2: all five applications replaced; q, single, explicit, SE and learned all recomputed. No WL139 higher-order state was retained.
  - N1: C0 with q@x1 from the v2 product (the WL139A historical control).
- Generator weights and input were held fixed in every arm. The input is the source state, which does not depend on the medium operator, so the generated incident field E is identical across arms.
  - The generator's training through the WL139 address proxy is a declared confound for the learned part of C1 / C2. It is not resolved separately; see Causal Interpretation.
- Path-order support at medium-first pixels: n1 = b1, n2 = b2, n ≥ 3 = b3 … b5. b6 is absent from every CoFLO arm. R0 (pt100, D = 6) contains it. The b6 control is reported separately from every medium change.
- Interface compatibility: the v2 per-address product operator and the physical diagnostic both plug into the existing state interface (incident `FunctionalField` → outgoing `FunctionalField`). No interface was changed. Nothing was added to `coflo/`.
- Focused checks (smoke):
  - C0check reproduces C0 within 1e-6 at every read;
  - call counts and seeds match the design;
  - B1 / B2 q equal C1 / C2 q;
  - the Stage E gate checked that every read is present and finite, b6 > 0 and there are 15 calls.
- Costs per medium application on the 3090 (not a performance experiment):
  - M1: 78–81 s, about 14× M0;
  - M2: 13–14 s;
  - M0: 5.5 s;
  - peak torch memory 16.5 GB (sss:0 with the B arms) and 13.6 GB (sss:2, C arms only).

### Measurement

- Tables: Stages B and C (sss:0) and Stage E (sss:2) above.
- In brief, medium ROI, sss:0 / sss:2:
  - total: C0 0.106 / 0.107; C1 0.041 / 0.041; C2 0.038 / 0.036;
  - n = 2: C0 0.099 / 0.100; C1 0.019 / 0.019; C2 0.027 / 0.018;
  - n ≥ 3: C0 0.102 / 0.104; C1 0.098 / 0.101; C2 0.093 / 0.094, with E ≈ 0.91 in C1 / C2;
  - n ≥ 3 + b6: C1 0.028 / 0.029; C2 0.025 / 0.023 (ADEQUATE);
  - total + b6: C1 0.020 / 0.018; C2 0.020 / 0.013.
- Functional states: C1's single, explicit and learned lie at C2's half-to-half spread on both configurations. q (C1 vs C2) is 0.012, against a spread of 0.006–0.007.
- Contact ROI n ≥ 3: E ≈ 1.06 in C1 and C2 on both configurations (NOT_EVALUABLE). C0: E 1.15.
- Surface ROI: unchanged by the medium response, ADEQUATE.

### Visual Observation

- The patch-ring and bin-wedge artifacts are present in C0 and Phase D and are kept by the n1-only substitution. They disappear in B1, B2, C1 and C2 on both configurations.
- Without b6, C1 / C2 keep a near-uniform under-bright n ≥ 3 band over the sphere. It disappears when b6 is added.
- Faint patch boundaries remain near the top limb in C1. C2 shows the physical-walk operator's Monte Carlo blotches.
- The floor shadow-boundary arc and the surface noise are the same in every arm.

### Causal Interpretation

These are the agent's reading; no frozen verdict thresholds apply.

1. Medium-response approximation. This was the source of the structured artifacts. Replacing only the terminal medium application (B1 / B2, with C0's incident fields) removes them.
2. Propagated incident-field error. It is small. Terminal and complete substitution differ by ≤ 0.003 in n = 2 and n ≥ 3 for the v2 product, and C1's downstream states sit at the physical-control noise floor.
3. Global generator approximation, and 4. medium training-proxy inconsistency. Neither is resolved above the control precision. With the corrected medium responses and b6 added, n ≥ 3 is ADEQUATE (0.023–0.029, SE 0.003) on both configurations, with E fixed. The two cannot be distinguished from each other, nor from b6-control noise, at that level.
5. Path-order truncation (order D). This explains the remaining n ≥ 3 deficit at medium pixels: about 9 % energy, uniform, removed by the physical b6.
6. Representation or readout limitation. None is demonstrated at the medium ROI, at this lattice and with these operators. The functional representation carries the physical-medium response to n ≥ 3 + b6 ADEQUATE and total + b6 0.013–0.020.

- The contact-ROI n ≥ 3 excess (E ≈ 1.06, the same under the physical medium) is not attributable to the medium response. The evidence cannot separate generator, coupling and sampling noise there.

### Unresolved Question

- The contact-ROI n ≥ 3 excess of about 6 % under C1 and C2. It is NOT_EVALUABLE at 218 pixels and 64 spp per half.
- The CoFLO pipeline itself has no order-6 path at medium-first pixels. The b6 that closes the gap is a physical estimate, and how the architecture should own that order is outside this batch.
- The faint top-limb patch boundaries in C1 were not quantified separately from the b6-control texture.
- The generator-vs-physical incident-field comparison of Stage D was not run (scope decision recorded above), so the generator's own error is bounded only by the ADEQUATE n ≥ 3 + b6 result.
- The secondary configuration changes only the box layout. Other medium geometries, camera poses, albedos and mean free paths were not tested.
- The v2 product operator costs about 14× the WL139 operator per application. Whether that is acceptable was not examined (out of scope).

### Architecture Verdict

Agent's reading; classification and adoption are the owner's.

- Correcting the medium response, at the terminal application or throughout, removes the SSS patch-ring and bin-wedge artifacts within the current CoFLO functional representation. This holds on the evaluated SSS sphere in two configurations, with the generator frozen and no interface change.
- The remaining medium-pixel error is the declared order-D truncation of the camera readout at medium-first pixels. It is another architectural component (path-order ownership), not the medium response.
- With both corrected (v2 product and physical b6 control), total error at the medium ROI is 0.018–0.020.
- The v2 operator is not promoted to canonical by this batch.

### Answers to the brief's questions

- Does complete v2 composition remove the remaining patch artifacts? Yes, on sss:0 and sss:2: C1 total 0.041. What visibly remains is the uniform n ≥ 3 deficit (order D) and faint top-limb patch boundaries.
- Does the physical-medium oracle remove them? Yes: C2 total 0.036–0.038, with its own Monte Carlo blotches.
- Which transport bands remain problematic? n ≥ 3 at medium pixels, through the missing b6 (E ≈ 0.91; ADEQUATE once b6 is added). The contact-ROI n ≥ 3 is an open estimate.
- If physical medium transport is insufficient, where does the remaining error enter? The remaining error with the physical medium enters through the camera readout's order-D truncation at medium-first pixels. The contact excess is unattributed.
- Is the existing functional representation sufficient for the evaluated SSS configuration? At the medium ROI and this precision, yes. No representation or readout limitation was demonstrated once the medium response and the order-D share were corrected.
- What limitations remain unverified? Those listed under Unresolved Question.
- Completion question. Correcting the medium response removes the structured SSS artifacts within the current functional representation. The remaining error originates from another component: the order-D path truncation of the camera readout at medium-first pixels. A contact-region excess of about 6 % stays unattributed at the available precision.

### Reproducibility

- Code:
  - `coflo/` = 70c51f37 (staged copy on LabServer69 `~/rest_coflo139a/repo`);
  - `experiments/coflo139b/` as committed with this record;
  - WL139 inputs as sha256-checked under WL139A.
- Env: LabServer69 RTX 3090, `~/NeuralShaderDemo/external/8dna26/.venv` (Python 3.10.21, torch 2.3.1+cu121, Mitsuba 3.5.1, Dr.Jit 0.4.6). Analysis on the local PC with `external/8dna26/.venv-cu128`.
- Checkpoints:
  - WL139 `sss_kernel.pt` and Global generator (Phase C) unchanged;
  - v2 kernel `results/coflo139a/atom_v2/atom_kernel.pt` unchanged.
- Sampling: Phase D budget (32 launches × 4,194,304 packets, 64 spp per half, two halves) and Phase D seeds (coflo 2392011 + 100000 h; configuration offset + 11 ci; build + 50; camera + 77 + 1000 ci; b6 probe build + 916).
- Commands (on 69):
  - `bash experiments/coflo139b/chain139b_main.sh`, then `chain139b_rois.sh`;
  - `bash experiments/coflo139b/chain139b_stageE.sh`.
- Analysis (local):
  - `analyze139b.py results/coflo139b/main evaluation/139B/main`;
  - `analyze139b.py results/coflo139b/stageE evaluation/139B/stageE view=sss:2 fixed_M=0.727`.
- Outputs:
  - raw `results/coflo139b/{smoke,main,stageE,stageE_smoke}` (local, gitignored) and the same on 69;
  - packages `evaluation/139B/main/` and `evaluation/139B/stageE/` (manifest.json with sha256 of sources and files).

## Owner review note (2026-12-23, appended after the final report)

- The owner observed that patch-boundary and within-patch artifacts remain visible in the corrected compositions (C1 / C2), and asked for their causal attribution.
- The final report's answer "Does complete v2 composition remove the remaining patch artifacts? Yes" overstated the result. The large rings and wedges disappear. Weaker boundary steps and within-patch structure remain, and they were not attributed in this batch.
  - A first check on this record's reads gives the cross-half systematic residual of the total + b6 at the medium ROI: C1 3.1 % and C2 2.2 % of the mean R0 luminance.
  - The independent-half residual correlation is C1 0.32 and C2 0.09.
- The owner assigned the attribution to WL139C (`docs/worklogs/139C_WORKLOG_SSS_RESIDUAL_PATCH_ARTIFACT_ATTRIBUTION.md`).
