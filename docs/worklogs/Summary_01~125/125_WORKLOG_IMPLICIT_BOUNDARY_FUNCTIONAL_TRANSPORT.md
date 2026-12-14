
# Worklog 125 — Implicit Boundary-based Functional Transport

## 2026-12-10 · Research direction and prospective freeze

The owner requested the second research hypothesis after WL124. This is an independent regular batch. It starts from LR3 `bdcf9184` in `codex/wl125-ibft` and uses the local RTX 5080. The question is whether boundary-aware functional communication can preserve joint spatial/angular information when the field is transferred to, consumed by, and projected at another interaction.

### Evidence informing the design

WL115/WL116 show the value and limits of conditional spatial output refinement on the SSS fixtures. WL117 provides the original positive `a` and `c` generator and the synchronized native comparison path. WL118I's joint BMW27 basis showed small angular recovery, and independent positive fitting only partly reduced smoothing. WL119B makes the optical event partition and emitter ownership explicit. WL120 measures room/optical correspondence loss, with unresolved input-field effects. WL121 shows concentration-specific first-flight gains from relationship-centric modeling. WL122 demonstrates that directly composed and consecutively projected operators have different errors. WL123 finds source-information loss smaller than the whole output-chain loss on the two dielectric concentration workloads. WL123A shows that signed first-order output is limited in capacity and positivity. WL123B's interpolation of archived means fails its qualification. WL123C evaluates existing checkpoints at continuous addresses; it has no newly trained continuous communication. WL124's spatial oracles improve, but the final-only learnt variants miss full R1L non-inferiority.

WL125 preserves the native full renderer and tests a new source-to-receiver route. It uses original analytic deterministic Fresnel branches to qualify an independent optical oracle component, authenticates the qualified sharp-panel physical probes, then tests a separately learned SSS route. The optical oracle is an independent component measurement. The learned implementation covers the SSS/opaque room workload.

### Domain, boundary lifecycle and state

Use the unchanged patch lattice. Group each original 2 × 2 angular group into one of 16 domains. Its coordinates are normalized patch u and v, elevation in linear cosine, and azimuth. For a room irradiance component after a Lambert receiver, the state uses spatial coordinates because Lambert reflection discards output-angle dependence by definition.

For normalized coordinate `x` in a domain define `s = 0.5 + n dot (x - 0.5)`. The per-domain plane normal is a uint8 code into a fixed 16-vector L1-normalized dictionary, and the offset is fp16. Plane fitting uses the source-independent free-space endpoint, surface class, material/finiteness, and registered geometry rays. The optical object uses the dominant valid Fresnel exit's room address as a geometry guide. Five threshold samples between .25 and .75 are tested with a minimum 12.5% proposal support on each side. Choose the largest reduction in geometry-feature variance, with a fixed plane when the guide is flat. Current radiance, evaluation queries and camera visibility are outside this fit. There is one plane per coarse domain.

IBFT2 stores one region indicator on each side. IBFT4 stores two linear hats per side in normalized projected distance. Their positive partition of unity allows a discontinuity at the plane and independent slopes on both sides. A ramp can capture smooth variation along the projection and a cut can capture one sharp seam. Oblique normals can couple spatial and angular coordinates. A single plane and two ramps impose measurable limits on multiple disjoint boundaries, angular peaks narrower than the regional support and curved silhouettes. Splitting the plane or increasing the number of regions after results would be another capacity decision.

Use original 64 scalar bins for the main matched transport control. Include a 16-domain scalar arm, a fixed one-axis plane at the same four-coefficient layout, and the eight-child regular subgrid as an upper budget bracket in optical and glossy qualification. Comparisons account for sparse operator memory and every additional boundary, descriptor, factor or temporary payload. Numerical allocation overhead and hardware memory sampling are reported separately.

### Algebra and ownership

Let `L(x,w;s)` be the incident field, where the final argument is the physical light configuration. `b_j = ∫ L phi_j dμ` are **flux moments** from finite physical samples. Their lumped measures are `m_j = ∫ phi_j dμ`. Oracle reconstruction is `sum phi_j b_j/m_j`. Mass-lumping is a positive approximation to inverting a coupled Gram matrix. It exactly preserves constant fields under consistent quadrature and can smooth nonconstant signals. Zero-measure coordinates contribute zero.

In the optical oracle, each relation sample maps through exact Snell/Fresnel branches to an output location. For a mass vector the sampled operator integrates `psi_i(mapped x) T(x) phi_j(x) / m_j` under the input measure, including escaped paths in the normalization. It produces receiving moments. The second operator uses the original cosine-sampled Lambert response and a second free-space flight. The singular local map branches with point correspondence; it is not represented as a smooth angular density. Geometry and material are rebuilt under the tested edit. Runtime applies two resident GPU CSR operators and discards the acquisition rays. Independently traced holdout fields separate first-stage source encoding and reprojection from full sequential composition. The integrated oracle measures a WL122 B1-type path family; an absolute 0.05 component screen does not establish the full dielectric camera HIGH gate.

In the learned ECRO path, `c_j(G)` acts on incident moments, `u = sum c_j b_j`, and `B_q,j = a_j(G)^T u`. The local response is conceptually `a c^T`; free-space `C_G` is a separate fixed operator built from original ray geometry, cosine quadrature and both endpoint stencils. Its rows are receiver moment coordinates. For sender radiance coefficients the scatter weight is `phi_recv(r) * w_r * phi_send(r)`, without sender moment normalization. Then `y_single = sum c_j E_j`. The unchanged native source branch supplies the existing Q/P multi-flight activation. The existing final CAR readout uses `y_single + y_global` with shared original ownership. Candidate supervision combines physical Bq at exact relation hits, projected receiver moments and inherited event-3 physical targets. A positive matched residual generator uses only frozen geometry tokens, boundary metadata and nearby inherited factors. It retains rank 16 and learns both c and a. The inherited CAR checkpoint remains an independent anchor. Retaining the native global path limits state savings even when a local branch is compressed.

```mermaid
flowchart LR
  L[Physical incident sample] --> N[Native directional source moments]
  L --> S[IBFT flux moments]
  G[Geometry and material] --> B[Source-independent boundary and hats]
  B --> S
  B --> M[Learned a and c]
  S --> U[Local activation u]
  M --> U
  U --> O[Outgoing functional sender coefficients]
  O --> R[Original relation rays and both endpoint stencils]
  B --> R
  R --> E[Receiver incident moments]
  E --> Y[Receiver single activation]
  M --> Y
  N --> Q[Preserved native Q and P path]
  Y --> D[Existing CAR HIGH readout]
  Q --> D
  L0[Physical LOW] --> I[Image]
  D --> I
```

### Development qualification and primary replication

The 5080 smoke ran two-trial float64 optical operator composition, positive analytic boundary and occluder contracts, the WL123C E2_T1 pinned-ray inspection, matched physical label generation, a short differentiable sparse communication train, and full camera prefix/lookup integration at 64². Native source and activation replay matched the original within 4.44e-8 relative L1 on N5. Distinct-source superposition was within 3.8e-8 before final linear readout, and zero was exact. These are development checks. Primary runtime and physical gates are fixed in [protocol125.json](../../experiments/ecro_ibft125/protocol125.json).

```powershell
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_ibft125/run125.py C:/Projects/ReST-GI/results/ibft125/primary
```

Primary evidence uses independent quadrature and physical draw seeds. Its input manifest records archive hashes, exact checkout, runtime and driver. Each stage writes a completion marker. A new seed attempt starts the deterministic training trajectory if the previous attempt did not finish. Source geometry and two registered lights each are distinct across the 32 training and eight validation geometries. The original procedure is available for reproduced states, and the planned rigid edit measures actual boundary and coefficient changes.

## 2026-12-10 · Optical precision diagnostic declaration

In the primary raster references the second-receiver split L1 is about 12–16% on LZ/S, and the 48-proposal room operator has a potential sampling-variance floor. Before attributing the composition result, run a separately labelled precision diagnostic on the same S/LZ cases. Object proposals increase from 512 to 2,048 per domain, room proposals from 48 to 384 per cell, and physical reference proposals from 4,194,304 to 8,388,608 per half. Keep all candidate and comparison layouts, lights, stages and physical measures. Report whether these changes account for the failure and preserve primary outcomes separately. The diagnostic emits the original 128-pixel VTL lens view of the isolated component and the peak location, neither of which changes the frozen primary decision.

## 2026-12-10 · Optimization sensitivity declaration

CAR1 reached the registered plateau. CAR2 improved the matched holdout composite by 1.50–1.59% in the final checkpoint window, above the 1% plateau rule. Run a separate CAR2 replay with the identical source archives, initial seed, loss, optimizer, case order and four arms. Evaluate at a minimum of 6,144 and maximum of 8,192 updates with the same 512-step checkpoints and 1% rule. Render F4_W0, N5_W0 and N8_W0 at the unchanged image protocol for each longer-horizon arm. This is a diagnostic of optimization sensitivity. The primary checkpoint and measurements are kept, and the diagnostic does not expand the architecture or tune on FRESH images.

For the sharp panel, an independent nonnegative least-squares diagnostic uses the same geometry boundary and the same fit/held ray split to estimate how much the lumped accumulation contributes. The per-source optimized coefficients are oracle-only and cannot establish the source-linearity claim. The optical precision diagnostic also records physical input flux outside the centre-frame hemisphere.

### Render-loop cleanup correction

The first primary renderer wrote both qualified F4_W0 streams before stopping in per-view cleanup. A benchmark edit had captured the prefix of the render-loop local name and attempted to release nonexistent variables. Restore cleanup of the render state and its actual representation map. The saved F4_W0 arrays and all preceding evidence are reused by the resumed runner. No estimator, gate, target, model, camera, or timing sample was changed.

## 2026-12-10 · Frozen primary physics, learning and execution

The exact positive affine-boundary synthetic field is reproduced. In the new ray/sphere occlusion case, held L1 is .272 for the native scalar angular layout, .248 for IBFT2, .244 for IBFT4 and .243 for the refined scalar bracket. The relocated occluder changes the selected plane. Rebuilding it reduces held L1 from .272 with the stale plane to .263 using identical current-source samples. The result is an approximate boundary representation of a curved shadow. The analytic two-transfer test has exact zero, distinct-source absolute error 1.33e-15 and relative direct-quadrature agreement 8.33e-15.

### Optical oracles and qualified sharp panel

Each row is the median over three registered lights. The first stage scores the historical focused region on S/LZ and floor near on O. The second stage scores the full room after the extra Lambert response and flight. E is the result of independent exact transport after applying the encoded source and before the represented first-receiver projection.

| Case | Arm | E · first L1 | First represented L1 | Second represented L1 | Logical two-operator MiB |
|---|---|---:|---:|---:|---:|
| S | Native | .841 | .835 | 1.350 | 23.71 |
| S | Fixed plane | .839 | .859 | 1.169 | 80.18 |
| S | IBFT2 | .826 | .844 | 1.095 | 19.38 |
| S | IBFT4 | .795 | .820 | 1.127 | 76.26 |
| LZ | Native | .596 | .483 | .769 | 34.18 |
| LZ | Fixed plane | .538 | .522 | .515 | 112.45 |
| LZ | IBFT2 | .632 | .654 | .487 | 27.08 |
| LZ | IBFT4 | .571 | .577 | .503 | 107.02 |
| O | Coarse scalar | 1.722 | .787 | .312 | 6.17 |
| O | Native | 1.862 | 1.714 | .961 | 7.59 |
| O | IBFT2 | 1.701 | 1.024 | .449 | 6.78 |
| O | IBFT4 | 1.704 | 1.073 | .475 | 25.87 |

At primary precision the sharp sphere first-stage IBFT4 gain is small even at over 3× the original scalar operator payload. The lens IBFT4 exact-source-decoding gain over native is lost at the first represented receiver (relative L1 .577 vs .483). The positive two-tap overlap expands sparse adjacency and increases operator storage. The second-stage median split L1 is .164 on S and .122 on LZ, so small differences and any 0.05 adequacy conclusion require the separate precision diagnostic. The frozen first-field and joint-budget criteria fail independently of that question.

Translating the optic by (+90 mm, 0, −60 mm) changes 110/512 object and 558/9,216 room boundary records. On the registered WL86 sharp panel the candidate's fitted positive moments are tested on 3,406/3,506 independent E2_T0/T1 relation hits. Native direct/receiving L1 is 1.021/.952 at T0 and .953/.737 at T1. IBFT4 yields 1.045/.973 and 1.141/.992. IBFT2 has fewer empty held supports than the native control, while its photometric errors are larger. These are physical sender and first-flight measurements. The learned renderer tests the SSS room. The new synthetic occluder is a controlled analytic sphere, with no assertion that it reproduces the historical owner-described fixture.

### Learning and execution on the RTX 5080

Physical training target acquisition took 89.8 s and validation acquisition 32.2 s. Each of 32/8 scene configurations uses two sources, with 24/64 draws per SSS sender query per half. The two reference replicas are pinned to original relation hits. Opaque lanes use the deterministic first-event measurement. Each arm has 19,552 trainable parameters. All reached 4,096 steps with best composite validation there. The CAR1 optimizer took 103.8 s and CAR2 took 102.6 s, with 472.5 MiB peak PyTorch allocation per seed.

| Frozen CAR seed | Branch | Direct sender L1 | Receiving L1 in its own moments | Event-3 L1 |
|---|---|---:|---:|---:|
| 1 | Native | 15.26% | 5.62% | 4.93% |
| 1 | Fixed plane | 15.23% | 4.79% | 4.97% |
| 1 | IBFT2 | 15.29% | 4.44% | 5.18% |
| 1 | IBFT4 | 15.33% | 4.78% | 5.04% |
| 2 | Native | 15.01% | 5.68% | 4.81% |
| 2 | Fixed plane | 15.02% | 4.94% | 4.90% |
| 2 | IBFT2 | 15.09% | 4.56% | 5.11% |
| 2 | IBFT4 | 15.04% | 4.85% | 5.00% |

Direct sender error improves from 22–26% at initialization to 15.0–15.3%. The SSS sender alone retains 35–37% held L1. Receiving loss in branch-specific moments can decrease from coarser projection. Native-moment substitutions and complete images are used to check whether that decrease preserves further usable information. For all learned arms, event-3 L1 is higher at the selected checkpoint than at initialization. The common objective therefore shifts accuracy among stages. The plateau outcome and reproduced original checkpoint distinguish this finding from an assumed native architecture ceiling.

| Arm | Logical MiB | Warm frame medians, seed 1 / seed 2 ms | Light-to-frame medians ms | Edit-to-frame medians ms |
|---|---:|---:|---:|---:|
| Historical | 327.27 | 44.30 / 44.07 | 60.07 / 58.32 | 981.44 / 987.99 |
| Matched native CSR | 367.98 | 43.99 / 45.20 | 61.38 / 60.38 | 1193.38 / 1198.48 |
| Fixed plane | 376.34 | 44.80 / 43.95 | 62.18 / 58.54 | 1199.95 / 1190.26 |
| IBFT2 | 348.93 | 45.03 / 44.21 | 63.57 / 59.38 | 1201.41 / 1201.99 |
| IBFT4 | 376.23 | 43.84 / 44.83 | 60.98 / 62.05 | 1186.80 / 1198.51 |

Benchmarks use the same physical LOW and final CAR lookup at 256² and 64 spp, with one warm-up and five synchronized trials per arm and seed. Median isolated HIGH query time is about .35–.43 ms. IBFT2 saves 5.2% of listed resident state versus matched native CSR and adds 6.6% versus historical gather. No branch qualifies on complete execution utility. The edit changes 918/20,320 boundary records, and every generated local factor row changes beyond the declared 2e-6 comparison tolerance in these two seeds. The latter includes geometry-message and shared-token effects. The measured implementation recompiles the geometry graph and demonstrates parameter reuse without demonstrating selective update locality.

## 2026-12-10 · Precision and integrated rendering evidence

### Precision and fitting substitutions

The higher-count S/LZ run reduces second-reference split L1 from .164/.122 to .116/.086. The higher geometry counts materially reduce composed errors, so the initial numerical values cannot be interpreted as a pure representation floor. At the higher counts the first S error remains .837 native, .840 fixed, .831 IBFT2 and .811 IBFT4, with first-reference split L1 .0049. The first LZ errors are .394, .463, .627 and .588 respectively, with split .0176. These depart from the 0.05 component screen by much more than sampled reference disagreement. The coarse scalar second-field L1 is .401/.229 for S/LZ, versus .581/.237 for IBFT2 and .602/.236 for IBFT4. IBFT2 improves the dense native second-field aggregate at lower cost, while the one-coefficient scalar control performs at least as well at lower cost again. This is no sustained advantage under the frozen joint rule. The lens VTL focused camera component has first-stage L1 .322 native, .429 IBFT2 and .416 IBFT4. The precise physical image retains a much brighter focused region and less granular second-receiver structure. The full dielectric HIGH camera criterion remains unmeasured.

The high-count source probe records about .97–1.35% of S incident flux below the patch-centre horizon and up to .125% on LZ. The constant and functional candidates use the same original clamped horizon. The recorded fraction is too small to explain the focal errors through flux loss alone, but relocation of grazing energy may affect a concentrated ROI.

On the held sharp-panel rays, nonnegative least-squares fitting reduces IBFT4 direct/receiving L1 from 1.045/.973 to .908/.841 at T0, and from 1.141/.992 to 1.084/.922 at T1, with geometry, domains, basis and test rays held fixed. This diagnoses a material effect from lumped projection. T0 improves over the native scalar fit, while T1 still trails it. Opaque and dielectric optical qualification uses the positive linear moment encoder. The additional sharp-panel per-source fit measures oracle expressiveness only.

### Actual SSS renderer

The two seeds render one HELD_SEEN and nine FRESH views at 512², with paired 4,096-spp seeds and original WL115 depth through event 24. Compared with the archived CAR1/CAR2 output, the historical arm reproduces HIGH within 2.83e-8 relative L1 over all streams. LOW pairing with the physical references has relative L1 at most 1.22e-8. The preserved Q/P branch is active in every learned frame. No test target or camera query enters the learned factor generator.

| Seed | Branch | Median near HIGH L1 | R1L failing windows aggregate | Complete 3% gate |
|---|---|---:|---:|---:|
| 1 | Historical | 2.419% | 2,177 | 0 / 10 |
| 1 | Matched native | 2.350% | 5,164 | 1 / 10 |
| 1 | Fixed plane | 2.359% | 5,958 | 0 / 10 |
| 1 | IBFT2 | 2.480% | 14,716 | 0 / 10 |
| 1 | IBFT4 | 2.411% | 11,102 | 0 / 10 |
| 2 | Historical | 2.444% | 3,446 | 0 / 10 |
| 2 | Matched native | 2.331% | 4,152 | 0 / 10 |
| 2 | Fixed plane | 2.354% | 4,173 | 0 / 10 |
| 2 | IBFT2 | 2.566% | 16,395 | 0 / 10 |
| 2 | IBFT4 | 2.455% | 10,589 | 0 / 10 |

Against the trained native comparator, IBFT2 exceeds the R1L margin in 18/20 view–seed pairs and IBFT4 in 14/20. The opaque HIGH region passes the matched margin in all 20; compared with historical CAR, IBFT2 exceeds the opaque margin twice and IBFT4 four times. The matched native branch improves median near HIGH versus the historical anchor and worsens aggregate local windows on both seeds. The comparison therefore retains both anchors. Near contact in N5, the common signed residual maps show additional darkening beneath the ball and a larger positive patch on the floor to the left in the adaptive arms.

At N5, IBFT2's native-projected receiver error is 6.26%/6.43% versus matched native 6.45%/6.51%. The branch-specific moment metric shows 5.08%/5.30% because it also reflects the receiving test layout. Per-ray physical sender L1 stays near 11.3–11.4% for all arms. Substituting the exact sampled physical sender through the frozen native receiver increases near HIGH error from the historical 1.99%/1.98% to 2.56%/2.45%. Projecting the IBFT4 sender into the native receiver increases near L1 from 2.28%/2.07% to 2.53%/2.24%. A more physical sender alone does not qualify the inherited receiver and CAR head under changed incident state. These interventions show an interface-compatibility issue. They do not identify the individual contributions of latent sufficiency, receiver calibration and the fixed multi-flight input.

## 2026-12-10 · Longer-horizon comparison and decision

The CAR2 sensitivity replay reaches the registered plateau at 6,656 updates. Its best validation composite improves by 2.01% for native, 2.19% for fixed, 1.91% for IBFT2 and 1.40% for IBFT4, relative to the same primary CAR2 arm. The two adaptive candidates select step 5,632. Their held event-3 L1 moves from 5.11% to 5.02% and from 5.00% to 4.94%. Rendering the longer-horizon selections on F4_W0, N5_W0 and N8_W0 yields zero complete 3% passes. Aggregate R1L windows over those three views are 380 for matched native, 275 for fixed, 2,767 for IBFT2 and 697 for IBFT4. At N5, IBFT4's R1L windows fall from 1,060 to 620 with longer training while near HIGH L1 rises from 2.071% to 2.203%. This verifies that more optimization can trade some local error against broader error under the same joint loss. It does not recover the non-inferiority decision on the three tested views.

| Architectural question | Bounded finding |
|---|---|
| Boundary-aware expressiveness | **Limited support.** An affine split is exact in synthetic qualification. One plane leaks through the curved synthetic occluder and misses narrower or more complex fields. Oracle fitting improves the sharp-panel T0 result, and T1 remains poorer than the native scalar fit. |
| Physical compositional fidelity | **Joint advantage not demonstrated.** Higher quadrature confirms material sampling variance. The tested compact family fails simultaneous first-field improvement, common-cost composition and the 0.05 component screen. |
| Algebraic closure | **Supported in scope.** The two positive coefficient operators compose into a fixed prescribed layout. Exact execution leaves substantial physical residuals. |
| Source linearity and ownership | **Supported in scope.** The encoder, resident geometry map, receiver moments and original Q/P branch preserve zero and distinct-source superposition. HIGH remains learned. |
| Geometry edit compatibility and locality | **Parameter reuse demonstrated.** The translated optic rebuild and four SSS edit states are exercised. The graph and learned factor outputs change after edits. Full rebuild is used, and selective locality is unqualified. |
| Learned communication | **Trainable and renderable with a frozen CAR anchor.** Both seeds and a matched optimization diagnostic run. Common-support intermediate gains are small and complete R1L non-inferiority fails. |
| Execution efficiency | **Required lifecycle benefit absent.** IBFT2 is smaller than matched CSR by 5.2% and larger than the historical branch by 6.6%. IBFT4 expands adjacency and adds state. |
| Absolute physical adequacy | **Unmet.** Optical component errors exceed the 0.05 screen, and both learned IBFT arms pass 0/20 complete SSS gates. The full dielectric camera HIGH contract is outside the qualified component evidence. |

**Replacement verdict: not supported for the tested geometry-fixed, one-plane positive family with the preserved ECRO interfaces.** Positive physical composition and training are technically viable under the measured domains. The loss of concentrated transport, the frozen receiver's sensitivity to sender substitution, and the compact branch's lack of complete state benefit block replacement. The experiment leaves open how much of the learned residual can be attributed separately to the local rank space, receiver calibration and the fixed native multi-flight branch.

### Reproducibility and artifacts

The implementation and primary protocol were frozen at `54d55752`. The first renderer's cleanup correction is `e38a0c7f`. Additional optical precision is declared at `6f1b432e`, the sharp fitter at `79536708`, and the matched training sensitivity at `7c01fece`. The attached code and protocols identify seed families and sample counts. The raw archive is `C:/Projects/ReST-GI/results/ibft125/primary`. Run `run125.py` with the command above, then `finish125.ps1` and `sensitivity125.ps1` against that root to reproduce the supplemental results and package. The repeated trials record synchronized phase timings, actual sparse adjacency sizes, logical state and sampled memory including the WDDM device load. The original and resumed stage and error logs are retained.

[Reviewer HTML](../../evaluation/125/index.html) · [Reviewer PDF](../../evaluation/125/index.pdf) · [SHA-256 manifest](../../evaluation/125/manifest.json)
