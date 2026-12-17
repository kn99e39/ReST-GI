# Research Roadmap — Dynamic Learned Transport Reuse

**Current as of:** 2026-12-09 (WL118D: BMW27 failure separated into target noise, loss bias, learnability and representation fidelity, Stage B stopped for an owner decision; WL118C: BMW27 training collapse attributed, one stabilisation candidate failed its short-run gate; dielectric line merged from branch `ecro_dielectric` on 2026-12-07 and 2026-12-09: WL120 Phase 1 completed, its frozen gate not demonstrated; WL121 completed, frozen label CONDITIONAL; WL122 completed, frozen Stage B outcome STOP; WL123 completed, frozen Stage B outcome STOP_OUTPUT_DOMINANT; WL123A completed, completion class D; WL123B Stage A frozen; WL123C completed, H1/H2 not supported on tested learned fixtures). **Role:** milestone dependencies, current bounded scope and next decision gate. [Research objective](RESEARCH_CENTRIC_TOPIC.md), [architecture contracts and candidate status](Architecture.md), and [evaluation strategy](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md) have separate owners. Individual batches, their results, verdicts and amendments are recorded only in [docs/worklogs/](worklogs/).

## Current frontier

### CoFLO scene-level integration

WL137 implements the owner's WL130B-centered CoFLO direction. The initial diffuse and optical components compose at finite order in D01. Historical matched quality remains below the original qualification, and Amendment 1 identifies direct footprint capacity limits in the original and bounded refined output spaces. Further affected training and an architecture decision remain open. The [integration contract](plans/WL137_COFLO_INTEGRATION.md) and [worklog](worklogs/137_WORKLOG_COFLO_FRAMEWORK_INTEGRATION.md) preserve the candidate and evidence.

### Functional receiver fidelity (owner direction, 2026-12-17)

The representation track returns to fidelity qualification after WL135B. GPU execution optimization is paused. The WL133–WL135B candidates and their integration limits are preserved for later resumption. The parallel Local-space Patch Partitioning work retains its own scope. WL136 evaluates the D01 smooth-sphere receiver information chain with fixed charts, relation and learned checkpoints. Future representation or training changes require a separate owner decision. [WL136 worklog](worklogs/136_WORKLOG_FUNCTIONAL_RECEIVER_FIDELITY.md) · [Reviewer package](../evaluation/136/index.html)

### Pose-invariant carrier and relation track

**Owner direction (2026-12-16).** Continue the geometry/relation track in parallel with the Representation track. Revisit learning stability when the integration evidence warrants it. Preserve the learned-transport objective and coordinate shared interfaces with the Representation track.

The primary patch-fitting requirement is **transform-invariant coefficient parameterization**, as defined in [Architecture §5](Architecture.md#transform-invariant-patch-parameterization-owner-contract). The purpose is to keep existing coefficients addressable and interpretable on the same surface domain after rigid motion, not to optimise adaptive resolution or to segment a mesh along its edges, seams or triangle boundaries. Mesh-local, UV, texture-space, object-local spatial and other suitable parameterizations are candidates, not prescribed solutions. Physically changed incident/outgoing transport must still be updated; unchanged representation coordinates do not establish unchanged coefficient values.

Research decision frontier:

- First qualify the existing B1-QP carrier against the actual functional coefficient-domain contract; preserve it where sufficient. A replacement parameterization is justified only by a demonstrated gap, not by a requirement to invent a new partition. Keep WL129's adaptive allocation result and WL131's discovery/quadrature verdicts as historical evidence for those mechanisms; neither resolves the coefficient-domain question.
- Continue relation construction, conservative invalidation and update economics using qualified geometry controls (including R1_SA where applicable), without assuming the current geometry candidate or a fixed H2 basis is the production ABI. Preserve joint endpoint/measure semantics, actual surface ownership and structural fidelity.
- Test representation correspondence and state validity separately: fixed support/basis/address and transported frames, physically affected versus representation-induced invalidation, post-Single-Flight coefficient reuse/update against same-architecture full recomputation, stationary receiver response, and complete measured update cost. Include frozen-factor controls and distinguish them from actual generator-update evidence. Do not infer coefficient reuse rates from relation reuse rates.
- Reusable Generator and higher-order incremental state remain separate open architectural questions. Account for global and message dependencies and coordinate interfaces across the geometry and representation tracks.

This current direction clarifies the earlier spatial-carrier sequencing below; it does not revise any frozen Worklog or approve any specific successor algorithm, run, batch number or production adoption.


The approved research milestone is **GM1** (below), with ECRO as the learned-global-transport implementation base and the learned ER closure as the local-scattering baseline. The dedicated Certified ER fidelity investigation is closed. Every further batch needs its own human decision.

### Functional Spatial Refinement (LR3)

WL124 completed the isolated CAR-16 replacement comparison on the LR3 lineage. FSR9 remains a research-only compressed HIGH readout. The tested learned decoders did not satisfy the complete replacement criteria. See [Worklog 124](worklogs/124_WORKLOG_FUNCTIONAL_SPATIAL_REFINEMENT.md) for the evidence and [reviewer packet](../evaluation/124/index.html) for comparisons.

### Implicit Boundary-based Functional Transport (LR3)

WL125 completed a geometry-conditioned boundary experiment on the LR3 lineage. The measured optical and learned SSS paths support positive functional communication as an implemented research candidate. The tested one-plane family missed the combined fidelity and practical replacement criteria. The architecture remains experimental. [Worklog 125](worklogs/125_WORKLOG_IMPLICIT_BOUNDARY_FUNCTIONAL_TRANSPORT.md) · [Reviewer package](../evaluation/125/index.html)


### Resolution-preserving Functional Transport Compression (LR3)

The local transport interface keeps the original 64 incident and outgoing addresses. Functional blocks are an experimental sender representation under the existing coupling, receiver, and global contracts. Candidate status and decision evidence are recorded in [Worklog 125A](worklogs/125A_WORKLOG_RESOLUTION_PRESERVING_FUNCTIONAL_TRANSPORT_COMPRESSION.md) and its [reviewer package](../evaluation/125A/index.html).

### Functional source and bidirectional transport (LR3)

Within-domain source coefficients are experimental. Controlled physical actions distinguish sources that have identical scalar inputs. Native 64-address communication, the receiver's scalar restriction, and the spatial decoder remain constraints on application. The measured bidirectional and FSR9 variants missed the held image gate. [Worklog 125B](worklogs/125B_WORKLOG_RESOLUTION_PRESERVING_FUNCTIONAL_SOURCE_ENCODING.md) · [Reviewer package](../evaluation/125B/index.html)

### Deferred validation — not a milestone or authorised batch

- **Material-distribution transfer (deferred falsification question).** An ECRO model trained on a near-mirror panel, evaluated without retraining on the original sharp-panel material, showed promising system-level robustness. How much of that apparent transfer comes from physically recomputed LOW versus genuinely reusable learned HIGH, and how much from the direction of the sharp-to-rough material shift? With frozen weights and unchanged geometry/light/readout controls, compare trained near-mirror and original conditions using independent physical LOW/HIGH references, separate LOW/HIGH/full errors, a fixed reflection ROI, uncertainty-qualified sampling and a declared roughness-shift test. Do not infer simultaneous geometry + material-edit coverage from it.

**Retained local-scattering decision (human, 2026-11-10):** The learned ER closure is the **primary development baseline for local material scattering**, not the selected final ReST-GI architecture. Its demonstrated scope is a coated-conductor family, learned descriptor-to-closure generalisation, local physical/runtime contracts and limited static rendering/economics. Dynamic interreflection, learned nonlocal intrinsic response and quality-matched end-to-end dynamic GI remain **UNTESTED with this baseline**. [Architecture](Architecture.md) owns the baseline contract. The approved *research milestone* is GM1; **no implementation batch or later milestone is automatically authorised**.

### Global development milestones — approved direction, not approved implementation batches

The sequence below defines **questions, dependencies, controls and exit decisions**, not a predetermined solver, learned C, spatial data structure or final architecture. A milestone can close negatively if its evidence is valid. Numerical gates, scenes, representation hypothesis, hardware accounting and stop conditions are frozen in each separately authorised experiment *before* its primary results.

| Milestone | Central question and bounded scope | Evidence required for a decision | Exit / dependency |
|---|---|---|---|
| **GM0 — local foundation** | Can one compact learned, physically admissible local scattering rule serve as the development starting point? | Direct-fit representation, learned generalisation and runtime contracts, qualified local rendering and measured costs. | **QUALIFIED for development**: learned **ER** primary; learned E lightweight control; neither is a nonlocal K or final architecture. No renewed local-closure search without new failure evidence. |
| **GM1 — dynamic directional interreflection** (**next**) | With frozen ER, can **sharp glossy/specular, multi-bounce, editable-visibility interreflection** be represented and updated under a **rigid occluder/object edit**, including changed radiance on stationary receivers? | At T0/T1, (1) original layered-BSDF physical path-traced reference; (2) full path tracing using the *same frozen ER* to isolate its local bias; (3) one explicit proposed global mechanism; (4) stale/no-update and same-mechanism full rebuild; (5) directional/highlight, signed-change, multi-bounce and visibility-affected/unaffected evidence; (6) all update/solve/readout/memory costs and a predeclared quality-matched edit-to-valid-output and per-frame accounting. No T1 supervision/oracle at runtime. | **Go** only if a valid directional global representation and edit response meet prospective quality and cost requirements; otherwise attribute representation / composition / update / economic failure before changing the hypothesis. Proving only an image match or implementing a full retracer does not complete GM1. |
| **GM2 — complex transport breadth** | Can the mechanism extend from the GM1 glossy case to **nonlocal material/interior response, transmission/SSS and heterogeneous multi-bounce paths** without double counting or losing spatial/angular support? | Independent physically qualified mixed-material scenes, first-exit and exposed-free-space path ownership, boundary-port and ballistic/scattered controls, local-vs-global error decomposition, static and edited fidelity plus cost on the same method. | Decide whether the same representation extends, needs a bounded compatible augmentation, or has an identified capacity/ownership limit. Do not equate the local ER closure with complete intrinsic K. Depends on an interpretable GM1 result. |
| **GM3 — edit generality and state validity** | Which parts of the transport state remain valid under **local deformation, global bending/twisting and self-contact/topology changes**, in addition to rigid motion? | Correspondence and dependency/invalidation evidence, edited-path coverage, negative stale-state controls, accuracy of unchanged and changed receivers, conservative/full fallback, total update and solver cost. | Define supported edit classes and explicit invalidate/rebuild boundaries; unsupported motion cannot be claimed. Depends on an eligible transport mechanism from GM1–GM2. |
| **GM4 — scalability and contribution qualification** | Does the supported method offer **quality-matched lifecycle advantage** on more complex scenes and repeated edits, including sufficiently accurate interreflection, compared with applicable prior art? | Scaling of relation discovery, angular state, memory, solve iterations and update locality; edit-to-valid-GI and sustained-frame cost including preparation/training amortisation; within-ReST-GI full rebuild and stale controls; physically aligned external **Neural Full Recompute** when actually invalidated, **Native Reuse** when valid, and separate path-traced re-render cost. Novelty claims must survive targeted prior-art comparison. | Decide final supported contribution and architecture viability (or a scoped negative). This is **not** permission to claim superiority before the comparisons run. |

**Across every milestone:** (i) fidelity **and** edit response **and** economics are evaluated together, not as isolated deferred optimisations; (ii) local ER approximation error must be distinguished from global transport/composition error; (iii) do not freeze a representation or selective-update algorithm prior to its mechanism hypothesis; (iv) preserve evidence of negative baselines and genuine full-vs-selective cost; (v) continue only after human interpretation/authorisation at each architecture decision. Rigid-first does **not** remove non-rigid or self-contact coverage from the final research objective.

## Parallel practical-dataset track (owner decision, 2026-11-30)

Dataset acquisition and preliminary practical-scene evaluation may proceed in parallel with the current mechanism-level research, before final architecture selection. The purpose is to expose previously unobserved structural failures, integration constraints and scaling risks early, not to assert final paper quality or performance. The mandatory SSS near-contact gate remains independent and unchanged: the sphere fixture is a controlled stress test for potentially scene-wide transport defects, not a reason to reduce its priority.

- **External benchmarks:** preserve the original scene and any original published evaluation sequence. Do not add custom geometry edits or animation sequences. Initial acquisition candidates are Dining Room (Dynamic Neural Radiosity), Animated Veach Ajar (ReSTIR PT), existing Living Room 3 (TransGI), Bistro Interior and Japanese Classroom. These are acquisition candidates, not an adopted paper suite; exact versions, licensing and sequence availability must be authenticated.
- **ReST-GI contribution-oriented datasets:** design new dynamic sequences separately, to expose geometry-induced transport changes on stationary receivers, sharp interreflection, higher-order transport, contact/separation and multi-object or articulated rigid motion. Apply applicable external methods to the same workloads where physically and operationally aligned. Volumetric and non-rigid coverage remain conditional on their respective physical contracts.
- **Controlled stress tests:** preserve existing fixtures and their correctness gates. Practical scenes complement, not replace, mechanism-level attribution.

The independently scoped external acquisition work (WL115A, originally non-numbered) covers source/asset acquisition, provenance, licensing, original sequence preservation, integrity, basic load/parse checks and compatibility inventory only. Adapter development, expensive physical references, training, actual scene experiments and custom dataset production require separate bounded authorisation. No architecture, milestone or final benchmark adoption follows from acquisition. See [evaluation strategy](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md#dataset-roles-and-provenance).

## Runtime optimisation — next parallel direction (owner decision, 2026-11-30)

Begin a bounded performance-optimisation track after the current LR3 full-depth/training-stability follow-ups (WL114A lineage, currently WL114C brief) and WL116A conclude and their evidence is reviewed. Completion is not necessarily a positive verdict; choose an authenticated, sufficiently stable candidate and freeze its semantics before optimising it. Do not assume the candidate is adopted or that the mandatory SSS gate has passed. This is a sequencing decision, not permission to launch an unspecified implementation batch.

Prioritise end-to-end profiling and quality-preserving implementation improvements: geometry/BVH update, relation discovery and coupling, HIGH generation and source application, intermediate memory/data movement, reconstruction/readout and frame execution. Use WL101's optimised path as historical engineering evidence, not as a timing proxy for later refined representations. Re-measure the chosen current candidate on matched static and repeated-edit workloads; distinguish edit-to-first-valid-GI, sustained frame latency, latency tails, and memory. Measure actual workloads at declared resolution, spp, hardware and quality; assess the existing 10 ms optimal / 15 ms target / 20 ms acceptable frame objectives and applicable approval gates without silently altering them. Count denoising separately and end-to-end when integrated.

Preserve physical ownership, source linearity, fixed-parameter geometry reuse, reference fidelity and all correctness requirements. Compare same-state full rebuild and selective update rather than presuming selection is faster. Changes to representation capacity, sampling quality, transport semantics or the research hypothesis require a separate decision. Dataset acquisition can continue independently. Optimisation does not replace unresolved SSS correctness, independent dynamic validation, or quality-matched external comparison.

**Status (2026-12-01).** The first bounded implementation-level optimisation pass of the existing ECRO family is complete. It is exact and representation-preserving. [Architecture](Architecture.md) §9 records the shared runtime's reuse contract and its remaining cost classes: representation-dependent heads, a full generator per geometry change, and unresolved implementation questions. Addressing those classes at the representation or operator level needs a separate owner decision.

**Status (2026-12-04, WL118).** Generator-state reuse after actual geometry edits was evaluated against the WL117 runtime on the same machine (RTX 3090). No exact or approximate mechanism gives a measured end-to-end advantage for new geometry states: the per-round global mean and the dense relation make every token and head change; an exact revisit memo helps only exact repeats; token-gated head reuse fails its response budget. The generator + apply share (1.5 ms at N = 1,270, 17 ms at N = 11,430 of the dynamic frame) is the bound for any such reuse. Changing the generator's dependency structure is an open owner decision; nothing is adopted. See [Architecture](Architecture.md) §9.

**Status (2026-12-08, WL118C; suffix of WL118B; nothing adopted).** The WL114C ECRO training recipe (VDEN OWN loss) does not transfer to BMW27: its training collapses to near-zero output on 3 / 3 seeds, with 12 or 128 items and in either target unit. LR3 recovers in every matched run. Attributed cause (Stage A interventions): the OWN denominator is computed from the same noisy target sample it is compared against. On BMW27's heavy-tailed 64-spp targets this moves the loss's optimum toward zero output. The trunk runaway, the global mean, the relation message, the optimiser state and head saturation are the route or the recovery blocker, not the cause. The one frozen candidate, a detached prediction-referenced denominator (training-only), removes the collapse but does not learn BMW27 within 3,000 steps: dev rel L1 is 1.23–1.38, worse than the zero output. LR3 passes. The frozen short-run gate failed, so full training was not run. A usable cross-scene training recipe for BMW27-class scenes remains open; see [WL118C](worklogs/118C_WORKLOG_CROSS_SCENE_GENERATOR_STABILITY.md).

**Status (2026-12-08, WL118D; suffix of WL118B / WL118C; nothing adopted).** A diagnostic stage frozen before evidence separated the BMW27 failure. (1) Target noise is large but finite-variance (variance ~ 1 / s) around persistent concentrated transport; the OWN loss prefers near-zero output at every tested budget (64-1,024 spp). (2) The representation's own oracle table is representation-limited on BMW27's learned part (noise-corrected systematic error 0.62 at 16 x 16 blocks, bias -17 %); explicit events 1-2 are exact. (3) With 16x lower target variance neither OWN nor PRD learns BMW27 on independent targets within 3,000 steps (noise-corrected error ~1, i.e. no better than zero output) and OWN still collapses; LR3 learns under every arm. By the frozen mapping Stage B stopped: reliable-target learnability is not demonstrated, and an architecture / horizon decision rests with the owner. No correction was run; see [WL118D](worklogs/118D_WORKLOG_STATISTICAL_TRANSPORT_LEARNABILITY_AND_FIDELITY.md).

**Status (2026-12-08, WL118E).** Independent testing qualified the event-2 boundary on BMW27 and LR3. Position variation within sampled BMW27 reflector slots dominated the measured contrast. The frozen spatial subdivision passed LR3 non-regression and failed the BMW27 static gate. The rigid-edit, controlled sharp-fixture and learning gates were ineligible. [WL118E worklog](worklogs/118E_WORKLOG_HIGH_REPRESENTATION_READOUT_FIDELITY.md)

**Status (2026-12-09, WL118F).** Stage A2 closed the bounded native-angle spatial adequacy test. Existing curvature allocation and supported children covered the retained BMW27 principal-reflector reads. Finer AABB cells reduced error across the sampled native and point-source configurations and failed the qualified BMW27 gate. The economical reusable layout remains unestablished. Matched allocation, a new candidate, dynamic validation and learning were ineligible. [WL118F worklog](worklogs/118F_WORKLOG_SPATIAL_TRANSPORT_ADEQUACY_AND_ALLOCATION.md)

**Status (2026-12-09, WL118G).** Address support was restored on all declared conditional query cohorts. The BMW27 principal reflector has verified projected surface collisions and substantial point-source response contrast. Matched normalization and reverse-hit response changes are small. The full native-source inference remained precision-unqualified at the frozen budget, so the matched-budget alternative and candidate stages were ineligible. Live-direction angular error remains a separate constraint. [WL118G worklog](worklogs/118G_WORKLOG_SURFACE_AWARE_HIGH_AND_PROJECTION.md)

**Status (2026-12-09, WL118H).** The 4×4×4 oracle diagnostic separates most measured BMW27 collisions at comparable state cost and fails the frozen point-source improvement gate. The targeted native-light audit qualifies precision for the retained 8×8 and still measures substantial oracle error. Historical planar reflection qualifies for E2 sharpness. The BMW27 and planar component views distinguish system-level reflection from independently qualified HIGH. A deployable representation, learned HIGH, dynamic reuse and deployment cost remain unmeasured in this batch. [WL118H worklog](worklogs/118H_WORKLOG_SURFACE_ADDRESS_DISAMBIGUATION.md)

**Status (2026-12-09, WL118I).** The matched-budget local response test closed at its Stage B gate. One fixed surface-anchor and angular-hat basis improved over parent averaging but failed BMW27 fidelity against the retained constant controls under both light conditions. Physical fixture, dynamic reuse and generator qualification were ineligible. No representation was adopted. [WL118I worklog](worklogs/118I_WORKLOG_LOCAL_HIGH_RESPONSE_RECONSTRUCTION.md)

**Status (2026-12-10, WL118K).** Camera Balance MIS qualifies for the inherited physical scatter contract. All three opaque BMW27 views retain a precision-qualified native HIGH residual at 4×4 and 16×16 spatial aggregation. Per-pixel precision qualifies only on Cam00. The run uses the validated owner-prepared scenes. The partition, angular and projection contributions to the residual remain unresolved. The result is evidence for the existing oracle and does not select a successor or change production. [WL118K worklog](worklogs/118K_WORKLOG_MIS_PHYSICAL_REFERENCE_AND_OPAQUE_BMW27.md)

**Status (2026-12-10, WL118K-S).** The opaque smooth-shading control retains a supported native HIGH residual on all three BMW27 views at both 4×4 and 16×16. Every full-frame paired change at those scales is within the declared uncertainty. The experiment bounds the effect of the tested shading-normal treatment. Spatial, angular, projection and readout contributions remain unresolved. [WL118K-S worklog](worklogs/118KS_WORKLOG_SMOOTH_OPAQUE_BMW27_CONTROL.md)

**Owner decisions (2026-12-12, WL127 brief "MIS-based Cross-scene Learnability and Training Stability").** These are owner decisions, not measured results:
1. The current Smooth NoGlass BMW27 native oracle is an accepted static native-fidelity development benchmark. It is not an unfinished static-rendering optimisation problem, and further BMW27 static native-fidelity optimisation is closed at this quality level. The WL118K / WL118K-S residuals and verdicts stay recorded unchanged.
2. Structural and dynamic fidelity take priority over isolated radiance-magnitude discrepancies. These include transport discontinuities, light leakage, contact artifacts, staircase / patch-boundary patterns and loss of important reflection structure. Quantitative errors remain documented; a static radiance error alone is not a reason to redesign the representation.
3. H1 (functional spatial refinement) and H2 (functional transport) remain independent functional-representation tracks.
4. Persistent object-local spatial carriers, Adaptive Patch Assignment, and incremental generator / global-factor state updates remain independent future milestones of this development track. Cross-scene learnability is the first of them.
5. The status of MIS in training must follow the evidence and keep two things separate: estimator qualification (WL118J / WL118K) and learnability under the unchanged ECRO / OWN recipe. WL127 tests the latter. Neither the experimental estimator nor any training recipe is canonical without qualification and owner adoption.

**Status (2026-12-12, WL127).** WL127 stopped at its frozen qualification gate with outcome TRAINING_INELIGIBLE.
- **Estimator correctness.** In both scenes, conditional area-light Balance MIS and NEE agree with the native scene-mixture estimator and with BSDF-only sampling.
- **Predictor precision.** The independent BMW27 predictor (2 × 512 Balance MIS proposals per slot) has whole-table split-half L1 0.40–0.62, above the frozen 0.35 cap. LR3 has 0.07.
- **Training targets.** At the 64-proposal training budget on BMW27, MIS lowers the second-moment and extreme-sample variance by 3–11×. It does not lower the L1 noise, the zero support or the slot concentration of the targets.
- **OWN diagnostics.** The OWN scale diagnostics are alike in both arms (γ* ≈ 0.06–0.08). They are unresolved, because the predictor is above the cap.
- **Learnability.** No training ran. The learnability of the unchanged ECRO / OWN recipe under MIS supervision is unmeasured.

For training, MIS remains an experimental estimator: it is not canonical and not adopted. No successor is authorised. [WL127 worklog](worklogs/127_WORKLOG_MIS_CROSS_SCENE_LEARNABILITY.md)

**Status (2026-12-13, WL127A).** WL127A closed WL127's evaluation gap. Its frozen continuation gate failed, with outcome FULL_TRAINING_INELIGIBLE.
- **Predictor precision.** The independent BMW27 predictor qualifies at 2 × 4,096 Balance MIS proposals per slot: whole-table split-half 0.21–0.30. Global stays above the cap on 4 of 6 panels.
- **OWN diagnostics.** With the qualified predictor, the OWN scale suppression persists in both arms: γ* 0.12–0.18, and loss(1) / loss(0) 3.3–6.5.
- **Matched training probes** (unchanged ECRO BASE / OWN recipe, 64-proposal targets, 3,000 steps, two seeds).
  - Every BMW27 run collapses to a near-zero output during the learning-rate warm-up (steps 74–79) and is stopped by the dead rule, under NEE and MIS alike, with the same dynamics per seed. The independent relative L1 is 1.000.
  - LR3 learns in both arms (whole 0.078–0.095). One seed per arm misses the progress clause.
- **Separation of the MIS questions.**
  - Physical estimator: qualified (WL118J / WL118K / WL127).
  - Variance reduction of the training targets: measured in WL127.
  - Training stabilisation on BMW27 at this recipe and budget: not supported.
  - Learned BMW27 transport fidelity: not achieved with either estimator.
  - Production or training adoption: none.

This does not show that ECRO cannot learn BMW27 under another objective, initialisation or estimator; none of those was tested. Full training and rendering were not run. No successor is authorised. [WL127A worklog](worklogs/127A_WORKLOG_MIS_TRAINING_LEARNABILITY_CLOSURE.md)

**Status (2026-12-13, WL129).** WL129 tested adaptive patch fitting on the ECRO spatial carrier at an equal budget (patch count, relation rays, angular bins), on held-out BMW27 smooth NoGlass, LR3 and three synthetic scenes. Frozen verdicts:
- **APF-H1, adaptive spatial allocation: CONTRACT_FAILED.**
  - A1 fails the C1 lookup contract on two synthetic scenes (1–2 float32 boundary ties in 2^20 rays).
  - Physical-field single-flight error A1 / B1 is 0.98–1.02, EQUIVALENT on all five cases.
  - BMW27 camera-level oracle error is EQUIVALENT on all three cameras.
- **APF-H2, persistent spatial identity: CONTRACT_FAILED** for both persistent carriers.
  - Lookup, frames, areas and bitwise return to T0 hold under rigid edits.
  - The frozen conservative invalidation misses 2–981 changed relation records per affected step on BMW27 and LR3 (same endpoint, different receiver label).
  - Posed barycentric excess exceeds its tolerance on those production meshes.
  - The historical grid re-partitions stationary patches under rigid edits (up to 9,379 id changes); the persistent carriers do not.
- **APF-H3: NOT_SUPPORTED.** Stratifying the relation rays in angle on the unchanged support reduces the error by 10–17 %, more than A1.

Generator training and learned inference were not run. Nothing is adopted. No successor is authorised. [WL129 worklog](worklogs/129_WORKLOG_ADAPTIVE_PATCH_FITTING.md)

**Spatial-carrier direction (owner decision, 2026-12-14; approved direction, not an authorised batch or implementation).** The owner set this order for the spatial-carrier line after WL129:
1. **Carrier qualification**: WL129A, a suffix of WL129, authorised 2026-12-14. It closes the numerical-correctness and dynamic-validity contracts of the B1 persistent carrier.
2. **Angular Stratification**: kept as the later comparison baseline (WL129 APF-H3 evidence). It is not implemented as a candidate.
3. **Adaptive Relation Sampling**: the next independent hypothesis. It would get its own regular Worklog number. **It is not authorised.**
4. **Transport-aware APF**: later.
5. **Incremental Generator**: later.

None of items 2–5 is implemented or authorised by this record. Each needs its own owner brief.

**Status (2026-12-14, WL129A).** WL129A (suffix of WL129; protocol `cq129a_v1`, frozen `cb933bb0`; LabServer69) qualified the B1 persistent carrier with one isolated candidate, B1-Q: B1 plus coincident-surface canonical receiver addressing. It ran on the 28 WL129 edit steps plus a 4-step numerical-boundary fixture.
- **Frozen verdicts.** All seven are SUPPORTED: persistent identity, surface addressing, rigid correspondence, receiver-label stability, conservative relation validity, selective invalidation utility and cross-process reproducibility.
- **Attribution.** Every WL129 failure was a numerical-boundary effect, not a missed dependency:
  - BMW27 round trip: float clip slivers of zero area;
  - posed barycentric excess: float32 vertex rounding on thin and needle triangles;
  - uncovered relation records: coincident primitives tying at the same ray distance, resolved differently after an acceleration-structure rebuild.
- **Original WL129 contract.** Not closed as written: the original C1 and barycentric criteria still fail. The replacement criteria are recorded separately.
- **Status of B1-Q.** It is qualified as a spatial research baseline. Selective validity is qualified separately. Production adoption is pending.

No successor is authorised. [WL129A worklog](worklogs/129A_WORKLOG_PERSISTENT_CARRIER_QUALIFICATION.md)

**Status (2026-12-14, WL130).** WL130 tested medium-aware composable H2 transport: the H2–ECRO functional response and geometry coupling, extended to internal optical transport with a learned interface-level boundary response. Protocol `mch130_v1` + Amendment 1 (an execution fix to Stage D reference reuse and sequential rendering); local RTX 5080; four convex homogeneous fixtures. **Central verdict: SUPPORTED.**
- **Scoped verdicts.** V1–V12 are SUPPORTED. V13 is CONDITIONALLY_SUPPORTED: parameters are ≤ WL128 C3, but learned composition takes 5.4–10.7× the physical time.
- **State.** The medium-aware atom state at dielectric ports equals the oracle with exact physics, including prism total internal reflection and 64 orders. The existing H2 moments lose the concentrated information (beam separation 0.18–0.35).
- **Learned response.** About 10 k parameters per material reproduce the physical composition: ≤ 3e-4 on smooth fixtures, 0.024–0.029 on the rough sphere. That is below WL128 C3 everywhere.
- **Rendering and reuse.** In actual ECRO rendering R is 0.999–1.005. With frozen weights, rigid-edit reuse gives R 0.999–1.001.
- **Scope.** For smooth interfaces only the energy split is learned; directions and TIR come from analytic kinematics. Optical scenes use the scalar H2 room-cell state.

Owner-approved direction (2026-12-14), recorded verbatim: "Extend the existing H2–ECRO functional response and geometry coupling to support internal optical transport. Do not select an independent object-level optical MLP as the primary development architecture." Nothing is adopted or merged. BMW27 Glass stays downstream and not authorised. No successor is authorised. [WL130 worklog](worklogs/130_WORKLOG_MEDIUM_AWARE_COMPOSABLE_H2_TRANSPORT.md)

**Status (2026-12-14, WL130A).** WL130A is a suffix batch of WL130. It covers camera-visible optical appearance and RGB
transport. Protocol `cam130a_v1`; local RTX 5080; 16 scenes x 2 views; WL130 checkpoints frozen.
**Central verdict: PARTIALLY_SUPPORTED.**
- V1–V4, V7, V9–V14 SUPPORTED; V5 and V15 CONDITIONALLY_SUPPORTED.
- V6 NOT_SUPPORTED: slab and prism refracted-background correspondence 0.918 / 0.946; the physical arm gives the same
  values.
- V8 NOT_SUPPORTED: C1 CAUSTIC chromaticity. It is identical in the original WL130 room-first readout.

Owner-approved priorities (2026-12-14):
1. Complete camera-visible optical appearance and RGB validation before BMW27 Glass.
2. Continue quality development alongside gradual representation and execution-cost reduction.

Nothing is adopted or merged. No successor is authorised.
[WL130A worklog](worklogs/130A_WORKLOG_CAMERA_VISIBLE_OPTICAL_APPEARANCE_AND_RGB_TRANSPORT.md)

**Status (2026-12-15, WL130B).** WL130B is a suffix batch of WL130 / WL130A. It re-evaluates the historical native-ECRO
information-loss benchmarks with the frozen WL130 / WL130A optical composition. Benchmarks: the WL123A loss ROIs, the WL119A
sphere floor caustic and the WL119B lens through-focal region. Protocol `hist130b_v1` (freeze `3bcd37f8`) + Amendments
1–2, both execution only; local RTX 5080; no training.
- Matched path families (sphere BOUNCE1, lens FIX through the lens): every arm against an exact probe reference R0.
- Historical native scalar R1:
  - It reproduces the WL123A loss: HIGH 0.434 / 0.611.
  - On the matched families: 0.504 / 0.713, energy 0.69 / 0.29, peak 0.25–0.44.
- WL130 composition (physical R3 and learned R4, both seeds): eps 0.000 ± 0.005 / 0.003 (ADEQUATE), energy 1.00, centroid
  ≤ 0.7 mm. This is at least as good as the historical fine oracle (0.032 / 0.031).
- Verdicts: V1–V4 SUPPORTED. V5 CONDITIONALLY_SUPPORTED: lens matched coverage 0.887 < 0.9. The unmatched 9–11 % of
  the class HIGH is a coverage gap that was not evaluated.
- Scope: two smooth-dielectric scenes. The learned response is a near-exact Fresnel fit.

WL130A stays PARTIALLY_SUPPORTED. Nothing is adopted or merged. No successor is authorised.
[WL130B worklog](worklogs/130B_WORKLOG_HISTORICAL_TRANSPORT_INFORMATION_LOSS_REGRESSION.md)

**Status (2026-12-14, WL131).** WL131 is a regular batch: geometry-driven relation discovery (R3) and relation-local
adaptive quadrature (R4) on the B1-Q carrier, the WL126 fixtures and the frozen WL126D H2 consumer. Protocol `gr131_v1`
(frozen `d3b5fbba`) + Amendment 1 (`8a7c89e6`); LabServer69.
- The original run stopped at the frozen completeness gate: 69 LR3 native hit rays were outside every record. The cause
  was a B1-Q canonical-address defect (a float32 end point in a 25 cm cell hash; 599 wrong addresses, all in LR3).
- Amendment 1:
  - item 1: piece-owned canonical address (B1-QP);
  - item 2: the persistent relation state excludes undefined miss bins and the execution-dependent flags bit 1, which
    are kept as diagnostics.
- The rerun passed C6 unweakened.
- Verdicts:
  - GR-H1 NOT_SUPPORTED: R3 regresses against R1_SA on BMW27 (+29 %) and LR3 (+30 %) and improves on 3 WL126 fixtures;
  - GR-H2 NOT_SUPPORTED: R4 regresses against R3 in 9/10 cases;
  - GR-H3 SUPPORTED: 14/14 functional units non-inferior;
  - GR-H4 SUPPORTED: 32/32 lifecycle steps exact in the persistent state;
  - GR-H5 NOT_SUPPORTED: 0/6 cases cheaper;
  - GR-H6: per-item interface feasibility with conditions, no transport implemented.

Owner direction (2026-12-14), recorded as given, not as implemented: "Develop and evaluate a geometry-driven coupling
architecture that decouples relation discovery from fixed angular sampling. Preserve the persistent spatial carrier
established in WL129A and establish a geometry infrastructure compatible with both scalar ECRO and H2 Functional
Transport." Nothing is adopted or merged. No successor is authorised.
[WL131 worklog](worklogs/131_WORKLOG_GEOMETRY_DRIVEN_RELATION_DISCOVERY.md)

**Status (2026-12-17, WL132).** WL132 is a regular batch: integration of native ECRO, the learned H2 functional state, the medium-aware optical module and XRI
reconstruction in one framework. Scenes: LR3 and the D01 room with one glass sphere. Protocol `int132_v1` (frozen `67bc609e`) + Amendments 1–4. Training ran on LabServer69, evaluation on
the local RTX 5080. **Central verdict: NOT_SUPPORTED**, through V1 (historical parity) and V2 (functional contract). The Amendment 4 corrected central is also NOT_SUPPORTED.
- **Qualification.** V1 fails on 23 of 152 comparisons with stored WL126D tables, at about 1e-7 relative. V2 fails on one statistical clause. Amendment 4 found both questions INCONCLUSIVE: the historical code and the native
  estimator fail the same controls.
- **Optical coupling.** V6–V9 SUPPORTED: learned room light enters the glass, and glass light reaches the learned receiver, with frozen weights. Family energies are 6–16 % above the reference. The excess
  disappears with a physical receiver, so it lies in the learned receiver. V10 (double counting) and V11 (rough glass seen by the camera) are INCONCLUSIVE.
- **Image error in the glass room (post hoc, one scalar seed).** The squared indirect error of H2 is 0.035–0.038 of the squared reference, against 0.104 for the scalar state.
- **LR3.** V12 CONDITIONALLY_SUPPORTED: H2 equals the scalar and native arms within about 2 % in image error and shows no gain.
- **Edits.** V13 SUPPORTED, 4 of 4 with frozen weights. Every update is a full rebuild; selective update is not measured.
- **Reconstruction.** Networks trained on native frames transfer to H2 frames within 1.10×.
- **Cost.** The integrated native frame takes 6.44 ms against 1.03 ms historically; H2 takes 11.98 ms per frame and 1.1 s per light change.

BMW27 (Stage F) was not opened; it needs its own amendment and an owner decision. Nothing is adopted or merged. No successor is authorised.
[WL132 worklog](worklogs/132_WORKLOG_UNIFIED_ECRO_FRAMEWORK_INTEGRATION.md), [reviewer package](../evaluation/132/index.html)

**Status (2026-12-15, WL133).** WL133 is a regular measurement-only batch: a baseline profile of the H2 transport economics. Protocol `prof133_v1` (frozen `9b587204`); local RTX 5080. Nothing was optimised, trained or changed. Parity held on every workload.

Established cost findings (synchronised medians; per-workload critical paths; S_max theoretical):
- **Native LR3 (WL117 B3).** Static frame 0.67 ms; source update 6.4 ms; full recompute 16.0 ms.
  - The generator takes 12.0 ms, and 54 % of it is the directional heads.
  - The dense gather matrix (1.39 % density) is the largest state, at 247 MiB.
  - scene86 geometry edits cost 4.9–5.4 ms per event.
- **H2 functional (WL126D E2 cohort, component level).** The functional sender's light-independent `kernels()` takes 7.4 ms of a 9.5–10.0 ms chain and is re-evaluated at every call. Scalar arms take 0.58 ms, low-rank arms 2.9–3.2 ms.
  - Dense coupling reads 10.3 % of the generated functional coefficients; native-bank coupling reads 0.9 %.
  - The camera readout is 94 % GPU-idle: 1.2 ms GPU busy in 20.8 ms.
  - A geometry edit takes 5.8 s, of which 4.7 s is the cohort geometry build.
- **Medium-aware optical (WL130A B_SPH).**
  - Camera side 1.29 s: launch / synchronisation-bound (kernels 2–3 µs, GPU busy 17 %). The learned interface excursion is 69 % of it.
  - The learned response costs 34× the physical response per row.
  - Receiver maps take 49 s and process every row at all 64 orders, although < 1e-3 of the exit energy remains after order 5.
  - A light-colour change recomputes every map, as a rigid move does.
- **XRI reconstruction.** It adds 1.2–2.0 ms per steady 4-spp frame, and 2.4–4.5 ms more when the camera changes every frame.

Unresolved: compute / bandwidth classes (Nsight Compute unsupported on the host), the native kernel timeline, per-order composition time, and every quality-matched comparison. No successor is authorised. [WL133 worklog](worklogs/133_WORKLOG_H2_TRANSPORT_ECONOMICS_BASELINE_PROFILING.md)

**Status (2026-12-13, WL128).** WL128 tested an object-local learned boundary-to-boundary response for dielectric internal optical transport on four fixtures (glass slab, tinted absorbing prism with total internal reflection, smooth sphere, rough sphere), protocol `opt128_v1` + Amendment 1, local RTX 5080. **Central verdict: NOT_SUPPORTED** (frozen rule: V8 actual learned response NOT_SUPPORTED).
- **Gates.** The oracle matches the Mitsuba light tracer (flux within 0.06 %). The lattice composition ledger closes to 1e-16. The learned response (C3, two seeds) passes G_C on the slab and both spheres (bias_3.125 0.001–0.095). G_C fails on the prism on the learned-contract superposition item: 4.4e-5 / 3.7e-5 against ≤ 1e-9. Accuracy passes (bias_3.125 0.054–0.093, flux within 0.08 %).
  - A labelled post hoc diagnostic attributes the superposition value to float32 kernel selection by batch row count: fixed-shape evaluation gives 7e-17.
  - Under the frozen rules the prism's learned response was not rendered or edited.
- **Rendering and reuse.** In actual ECRO rendering C3 recovers the oracle improvement on every rendered fixture (R 0.9999–1.012). After a rigid edit with frozen weights, the reused response gives R 1.000–1.012 against stale 0.014–0.020 (G_E pass on both spheres).
- **Scoped verdicts.**
  - SUPPORTED: V1, V5, V9, V10, V13.
  - CONDITIONALLY_SUPPORTED: V2, V7, V12.
  - INCONCLUSIVE: V11 (receiver region below 2 noise).
  - NOT_SUPPORTED: V3, V4, V6, V8.
  - Specifics: per-family spatial error on the prism and rough sphere (TRT / TRkT bias_3.125 0.13–0.33 > 0.15); the H2 7 × 3 source interface inadequate on every fixture; 7 × 7 adequate only on the slab; one rough-sphere seed misses the beyond-C4 flux criterion.

Nothing is adopted. No successor is authorised. [WL128 worklog](worklogs/128_WORKLOG_OBJECT_LOCAL_BOUNDARY_TO_BOUNDARY_FUNCTIONAL_OPTICAL_TRANSPORT.md)

### WL134 internal optical execution evidence

The smooth-sphere compiled operator is the strongest measured candidate for faithful intrinsic reuse on that domain.
The complete B_SPH update changed from 50.905 to 31.320 s, and the rigid E2_MOV update from 51.363 to 30.169 s.
Current source queries and exterior maps were rebuilt after movement. Held optical HIGH differences were at floating-point
scale. A separate contribution-bounded adaptive policy saved work on absorbing and prism samples. Its combined sphere
variant helped the tinted workload and was slower than compilation alone on the clear sphere. The fitted order profile
preserved the continuous reconstructed exit geometry and introduced small measurable weight errors. The original 64-order
baseline and optical depth contract are preserved. General mesh, rough and integrated CoFLO performance are open.
[WL134 worklog](worklogs/134_WORKLOG_INTERNAL_OPTICAL_TRANSPORT_ECONOMICS.md).

### WL134A general optical execution attribution

The retained forward path spends substantial time preparing exit-boundary and receiver addresses across the unchanged sphere,
prism and lens fixtures. Matched counterfactuals isolate repeated face predicates and repeated dynamic index materialization.
The preaddressed deposits themselves are small in the bounded replay. The measurements support investigating common device-side
addressing while preserving the exact spatial-angular exit, medium, branch and order contracts. The owner requires the same
general execution method across supported geometries. The evidence does not establish the effect of graphs, fusion, or a broader
runtime architecture. A future implementation needs separate authorization. [WL134A worklog](worklogs/134A_WORKLOG_GENERAL_OPTICAL_EXECUTION_OVERHEAD_ATTRIBUTION.md).

### WL134B geometry-general optical execution

The experiment-local device boundary and receiver path preserves the checked sphere, prism and lens addresses. A local
normal-input kernel removes additional host face predicates from the original composition. On original sampling budgets,
the cumulative candidate reduced the B_SPH update from 54.20 to 47.70 s and the actual E2_MOV edit from 56.90 to 48.88 s.
The two original S128 and L132 camera halves reproduced the retained concentrated signals pixelwise. The exterior first-hit
backend and transport ownership are preserved. The general execution findings apply to the admitted geometry descriptors.
Future carrier integration, general meshes and integrated CoFLO performance remain open. Candidate adoption remains an owner
decision. [WL134B worklog](worklogs/134B_WORKLOG_GEOMETRY_GENERAL_DEVICE_SIDE_OPTICAL_ADDRESSING.md).

## Dielectric transport line — optical-correspondence direction (owner brief, 2026-12-06; branch `ecro_dielectric`)

After WL119B, the owner set the next dielectric question as a new representation class rather than more resolution for the same grid:
can the structured optical correspondence between incident and outgoing phase-space states represent smooth-dielectric transport more
efficiently than a discretised spatio-angular radiance field, while external higher-order transport stays the responsibility of learned
transport? The owner's brief was titled WL110 and renamed **WL120** by the owner. The gates below are research commitments, **not
authorisation to execute Phase 2 or 3**; each needs its own owner decision.

- **Phase 1 — WL120 (authorised; completed 2026-12-07, status below):** demonstrate dielectric representation utility: information loss against cell averaging, practical
  incident-field sufficiency, quality-versus-cost, object-local reuse under source changes and rigid edits, and compatibility in principle
  with learned external transport, on the sphere and the lens. A positive result requires more than exact local optics.
- **Phase 2 — deferred: architectural compatibility.** Determine whether integration requires a dielectric-specific extension, a
  generalisation of the existing response contract, or a major internal ECRO redesign. Record integration risks found in Phase 1.
- **Phase 3 — deferred: material coverage and regression.** Verify preservation of every previously supported material and transport class
  at its *authenticated* historical scope: diffuse; glossy and specular; near-mirror and sharp interreflection; SSS including near-contact
  correctness; layered and other material responses; full-depth transport; dynamic scene response; source linearity and learned-state
  reuse. Coverage must be authenticated from existing evidence, not assumed.

No adoption, ECRO integration, global LOW/HIGH change or main-branch change follows from Phase 1; the owner decides at the boundary.

**Gate status (2026-12-07).** Phase 1 ran to completion (no stop rule fired). The frozen Phase-1 gate is **not demonstrated**. Its
blockers are computational cost, external-field sufficiency with a compressed map, compact optical representation, and lens evidence
(precision-limited). Phases 2 and 3 remain unauthorised and nothing is adopted; the owner decides at this boundary.
- Results and scoped verdicts: [WL120](worklogs/120_WORKLOG_OPTICAL_CORRESPONDENCE_DIELECTRIC_REPRESENTATION.md).
- Representation facts: the dielectric coverage note in [Architecture](Architecture.md).

**Merge (owner instruction, 2026-12-07).** Branch `ecro_dielectric` was merged into `ecro_lr3_adapter`. It carries WL119A, WL119B and
WL120: the experiment-local code (`experiments/ecro_d01`, `ecro_d01b`, `ecro_oc120`), protocols, worklogs, reviewer evidence
(`evaluation/119A`, `119B`, `120`), the OCQ plan and these notes. The merge adopts nothing. It makes no ECRO integration and no LOW/HIGH
change, and Phases 2 and 3 remain unauthorised.

**Merge (owner instruction, 2026-12-09).** Branch `ecro_dielectric` was merged into `ecro_lr3_adapter` again. It carries WL121, WL122, WL123, WL123A and the WL123B Stage A freeze: experiment-local code (`experiments/ecro_rc121`, `ecro_cl122`, `ecro_si123`, `ecro_oi123a`, `ecro_sr123b`), protocols, worklogs, reviewer evidence (`evaluation/121`, `122`, `123`, `123A`) and the branch notes below. The merge adopts nothing and changes no shared code; WL123B is in progress on `ecro_dielectric`.

**WL121 — relationship-centric transport representation, rapid feasibility (owner brief, 2026-12-07; regular batch; authorised).**
Question: can one relationship-centric representation (transport correspondences, weights and distributional responses, instead of
materialised discretised outgoing fields) express concentrated (smooth glass sphere, lens and through-lens) and distributed (one diffuse
control) transport with a better quality-versus-cost than an ECRO-compatible grid, with source information accounted for? Fixed geometry,
held-out sources and readout points; no ECRO integration, no LOW/HIGH change, no generator training, no successor.

**Status (2026-12-07):** completed (freeze `8ae2b7e5`, Amendments 1–2; no stop rule fired). The frozen architecture label is
**CONDITIONAL**: the concentrated-transport advantage is supported with constructible source information, while the distributed control
is not supported under the same principle. Nothing is adopted; no integration or successor is authorised; the owner decides at this
boundary. Results, scope and caveats: [WL121](worklogs/121_WORKLOG_RELATIONSHIP_CENTRIC_TRANSPORT_REPRESENTATION.md).

**WL122 — continuous local transport operator, rapid feasibility (owner brief, 2026-12-07; regular batch; authorised; local RTX 5080 by
owner placement).** Question: does a joint spatial-angular local basis on input cells with an oracle-projected coefficient operator
(constant basis = the cell grid) represent sub-cell transport better than grid refinement at matched cost, with one contract for
concentrated and distributed transport, with ECRO's practical source, and through composition without state growth? Fixed geometry,
oracle projection, no generator training, no ECRO integration, no successor.

**Status (2026-12-07):** completed (Stage A freeze `26b9e57c`, Stage B freeze `4a481985`; no amendment). Stage A: every capacity rung
beats matched-byte grid refinement on the gated concentrated estimands under both source regimes, with no rung at adequate absolute
quality. Stage B: concentrated → distributed composition NOT_SUPPORTED (no intrinsic advantage); distributed → concentrated (HIGH family)
CONDITIONAL. Frozen outcome **STOP (B1: NO_INTRINSIC_ADVANTAGE)**. Nothing is adopted; no integration or successor is authorised; the
owner decides at this boundary. Results, scope and caveats: [WL122](worklogs/122_WORKLOG_CONTINUOUS_LOCAL_TRANSPORT_OPERATOR.md).

**Direction decision (owner, WL123 brief, 2026-12-07).** Dielectric work returns to the existing ECRO architecture. Major
representation-replacement research is **temporarily suspended**. WL121 and WL122 are kept as historical exploratory representation
studies, not as disproven architecture classes; all historical candidates and evidence are preserved.

**WL123 — ECRO source information preservation (owner brief, 2026-12-07; regular batch; authorised).** Question: can ECRO preserve
useful sub-cell source information at modest cost while keeping its learned transport, output state and readout? Stage A first
attributes, on the actual ECRO transport target (HIGH, reflected incident fields), the error to binned source information, within-cell
source information, output representation and operator fitting; Stage B (one compact source encoding with a minimal input-side
adaptation; ideal utility, then bounded fitting) runs only if Stage A shows material source-side potential. Output representation is not
expanded to compensate; no main-branch change, adoption or successor. **Completed 2026-12-08.** Stage A: PROCEED_B (material
source-side potential only on the through-lens focal HIGH, recovered mainly by angular sub-bins). Stage B: frozen outcome
**STOP_OUTPUT_DOMINANT**. With the object's sender table in the chain, an exact source still leaves 0.608 (through-lens focal HIGH) and
0.426 (glass-sphere floor caustic HIGH) against the 0.05 tolerance. The one candidate (direct incident part at 16 angular sub-bins,
8.5x input state, 5.5–6.8x EXC entries) gives a material gain of 0.066 that survives practical acquisition and fitted EXC tables, and
leaves the class-2 caustic unchanged. Learned-generator behaviour is unmeasured. Nothing is adopted; no successor is authorised; the
owner decides at this boundary. Results and scope:
[WL123](worklogs/123_WORKLOG_ECRO_SOURCE_INFORMATION_PRESERVATION.md).

**WL123A — ECRO output information preservation (owner brief, 2026-12-08; suffix batch of WL123; authorised).** Question: can
the output-side transport information loss WL123 measured (object sender table and room readout) be resolved by a bounded modification
of the existing ECRO representation, preserving its learned assets, with a practical quality-cost trade-off? Stage A attributes the
loss (sender spatial / angular / joint resolution, receiver readout, interactions) with an exact source; Stage B applies the minimal
ECRO-compatible refinement; Stage C (one additive sub-cell candidate consumed by the intermediate transport) only if B is insufficient
and evidence supports it; Stage D checks practical source, EXC transmission, checkpoint preservation and cost for the best single
candidate. WL123 tolerances kept. No new architecture, main-branch change, adoption or successor. **Completed 2026-12-09
(completion class D).** Oracle level (exact source, exact local transport). Stage A: A_PARTIAL — the sphere floor-caustic loss is the
object sender table, mainly spatial; the through-lens focal loss is the room readout plus the sender, mainly angular. Stage B:
B_PARTIAL — selective two-tier output refinement reaches 0.027 through the lens at about 300x the ECRO output state (0.08 of uniform
fine); on the sphere caustic it leaves 0.096, while the fine sender tier on every slot (4096x) reaches 0.033. Stage C: C_INSUFFICIENT —
one first-order sub-slot term (4.6x state) halves the ECRO error (0.226 / 0.267) but is worse than the refinement and fails
non-negativity in its class-1 sender part. Stage D was not reached; practical source, EXC and learned integration are unmeasured.
Nothing is adopted; no successor is authorised; the owner decides at this boundary. Results and scope:
[WL123A](worklogs/123A_WORKLOG_ECRO_OUTPUT_INFORMATION_PRESERVATION.md).

**WL123C — ECRO internal factor utilization (owner brief, 2026-12-09; completed).** This follows WL123B's
same-state radiance reconstruction stop. With frozen trained checkpoints, H1 evaluated the outgoing head at the actual local
query direction with interpolated existing embeddings. H2 used the existing CAR spatial factors with the source activation in
the actual intermediate flight. Neither passes its fixed sender-and-E1 gate (H1 SSS 0/4, glossy 0/2, H2 SSS 0/4). H2 improves
whole-receiver E1 in all four SSS runs while its near-contact sender and image errors do not consistently improve. The tested
learned scope is SSS and glossy. Learned dielectric applicability and deployment frame economics remain unmeasured.
No architecture decision or successor is authorised. [WL123C](worklogs/123C_WORKLOG_ECRO_INTERNAL_FACTOR_UTILIZATION.md).

## Current decision boundary

**Current decision (human, 2026-11-13):** ECRO is reinstated as the **central learned-global-transport implementation base** for GM1, while the learned ER closure remains the local-scattering baseline. The original ECRO v0 verdict remains NOT SUPPORTED under its frozen sharp/held-out gates: this is a starting-point selection, not adoption or a successful rerun. The explicit comparator relations and the sampling/projection diagnostics remain immutable null/comparator evidence, not a replacement for learned global transport. The next architecture decision must isolate **one falsifiable ECRO-lineage representation/training/ownership hypothesis** that addresses the measured learned-flight sharp deficit and compensation without sacrificing source-independent reuse, edited-geometry response or quality-matched economics. Fix the physical/angular interface, T0/T1 and held-out controls, independent references, matched explicit comparator and prospective gates before an authorised evidence run. Do not tune the original ECRO v0 result retrospectively, promote an explicit candidate as the project goal, or launch an automatic successor batch.

**Mandatory SSS near-contact correctness gate (owner direction 2026-11-24; independent of the external-baseline / contribution-approval track):** **NOT_RESOLVED.**
- *Required:* the SSS near-contact artifact must be resolved by actual learned ECRO, across independent cameras and changing contact configurations, without per-state retraining. Average quality, runtime or other material classes cannot compensate for it. Only RESOLVED is eligible for milestone approval.
- *Current blocking mechanism:* the spatial resolution of the higher-order output on the near-contact (lowest-ring) sphere patches. 2×2 sub-patches are insufficient under a qualified camera-independent construction. A 4×4 uniform table is sufficient post hoc on one fixture.
- *Open decision (owner):* adopting a finer or adaptive output representation would be a new hypothesis.
- *Update 2026-11-25 (WL113; gate still NOT_RESOLVED):*
  - **Oracle (physical construction).**
    - A camera-independent dense 4×4 uniform table removes the depth-matched artifact in independent configurations: all WL112 bands at all 14 contact-valid views.
    - The compact VHS ∪ MEDIUM support keeps the contact fidelity but not the sphere silhouette.
    - 4×4 still leaves a residual within about 10 cm of the support. Against the approved 3 % contract this fails the localisation and ring requirements (R1L, R4).
  - **Learned dense-4×4 ECRO.**
    - It reproduces the oracle at contact configurations, with exact rebuild and revisit.
    - It has a learned bias of about +0.01 to +0.016 at new positions and in lifted states.
  - **Full depth.** Every depth-6 representation fails the full-depth 3 % contract through truncation (−7 to −17 % in the near ROI).
  - **Remaining blockers:**
    - contact-scale resolution below 4×4;
    - learned generalisation at lifted / new positions;
    - transport depth.
- *Update 2026-11-26 (WL114; gate still NOT_RESOLVED; R3 and R9 not run):*
  - **Depth.** Full-depth HIGH supervision of the unchanged ECRO architecture (an effectively full-depth target of ≤ 24 events on this family) removes the truncation at contact, at unchanged inference cost. The frozen H1 verdict is INCONCLUSIVE.
  - **Approved 3 % contract still fails** for the full-depth dense oracle and for both learned seeds.
  - **Remaining blockers:**
    - near-support spatial resolution or projection (R1L everywhere, most R4; oracle-level);
    - lifted-state (30–100 mm) dense-oracle over-brightness (+2.5 to +4.9 %);
    - a smaller learned excess at lifted / new positions (≤ about +2 %).
  - **Living Room 3:** the full-depth reference is qualified (Ref-65). The learned LR3 stages were not run (execution-stack constraint).
  - *Update 2026-11-29 (WL114A, LR3 learned stages run locally after the Mitsuba 3.6.4 adapter port):*
    - **Frozen verdict: NOT EVALUABLE (collapse).** The matched D6 arm collapsed in both seeds (early training instability).
    - **Descriptive:** the one full-depth arm that trained (K* = 96) reproduces its own oracle (learned error 0.003 LDR RMSE) and reaches GI LDR RMSE 0.0157 vs Ref-65. For comparison, the D6 oracle is 0.0998 and the 96-event physical render is 0.0141.
    - *WL114B (2026-11-30, diagnostic):* the collapse is an optimisation failure of the train102 recipe on LR3, not a representation limit.
      - Exactly-zero-target cells (35–45 % of cells), with a near-zero OWN denominator, drive the output down by orders of magnitude during the warm-up. Steps near peak learning rate then kill the softplus heads.
      - Over 2,000 steps and 12 runs per variant: excluding zero cells or raising the denominator floor gives 0 collapses; lower lr or a longer warm-up gives 1 / 24; Adam eps gives no change (V0 6 / 12).
      - No recipe is adopted, and the WL114A verdict is preserved.
    - *WL114C (2026-11-30, suffix):*
      - With the per-light OWN floor raised to 0.5 (VDEN), training is stable over the full horizon in 6 / 6 runs.
      - The matched D6 / full-depth comparison supports full-depth learning on LR3: H1-LR3 SUPPORTED, 3 / 3 pairs.
      - WL114A's full-depth quality is reproduced on 3 / 3 seeds.
      - The recipe is NOT ELIGIBLE: a frozen low-positive table criterion misses by 1.5 % in one arm, while image-level dark fidelity is preserved. Adoption is an owner decision.
      - Runtime and dynamic LR3 validation are not run.
    - *WL114D (2026-12-02, suffix diagnostic; nothing adopted):*
      - The false dark line in the LR3 sofa creases (full-depth oracle readout and learned ECRO) is a spatial-resolution artefact of the 25 cm patch table.
      - At a crease, the second camera vertex usually lies within 10 cm of the camera point, and its radiance toward the camera point is 1.4–2.8× the patch average. 92–94 % of the deficit comes from such paths.
      - Patch-averaging the point reproduces the table (S / T 1.00–1.01); bin-averaging the direction does not change the exact value (A ≈ E ≈ 1.40–1.48 × T).
      - Excluded causes: direction bins, the probe estimator, depth, learning and e2.
      - Scope: one scene, one view, D6 table; no correction was tested.
- *Update 2026-11-27 (WL115; gate still NOT_RESOLVED; R3 and R9 not run):*
  - **Spatial.** A geometry-adaptive refinement (CAR-16: 16×16 on about 5 % of cells near other objects) removes most of the localised near-contact error. This holds in the oracle and in learned ECRO on independent and fresh configurations: R1L windows −64 to −82 %, innermost ring and lifted bias about −40 %. Dynamic R7 tracking now passes.
  - **Not resolved.** A broad +2–2.6 % near over-brightness remains under the uniform measure at any spatial resolution. It is the within-bin angular measure on the contact patches, so the approved 3 % contract still fails. The learned candidate's frozen H2 is INCONCLUSIVE.
  - **Remaining blocker:** directional (bin) resolution on the contact patches. It is outside the spatial scope and needs an owner decision.
- *Update 2026-11-30 (WL116; gate still NOT_RESOLVED; stopped at Stage A):*
  - **Angular information.** Within-bin angular sub-bins on the CAR-16 support remove most of the remaining bias (near +0.46 %, ring 1.5 %, lifted 0.44 %, R4 45 / 48 at 8×8 sub-bins), with R7 passing.
  - **Not adequate under the frozen rule.** The 8×8 oracle passes 0 / 48 views (silhouette RMSE, R1L); post hoc these failures behave as table estimator noise (half / full RMSE ratio 1.40). Whether a camera-independent table can meet the full contract is undetermined.
  - **Not run:** the compact representation (CAR × geometry-only within-bin modulation), its learned version, independent / dynamic / source-response validation and cost. Any continuation (e.g. a larger per-slot sample budget) is an owner decision.
- *Update 2026-11-30 (WL116A; gate still NOT_RESOLVED; stopped at Stage A1):*
  - **Precision not qualified within the declared budget** (N ≤ 1,024 per slot): one of eight pilot checks misses by 4 %. No joint / form adequacy decision was made.
  - **Pilot evidence (post hoc, 4 views):** the WL116 failing classes of the 8×8 table vanish at N = 1,024 with unchanged bias, so the WL116 stop currently reads as an oracle-precision limit, not a demonstrated representation limit. Full-set adequacy and every later stage remain unmeasured; any budget beyond the protocol is an owner decision.
- *Update 2026-12-04 (WL116B; gate still NOT_RESOLVED; stopped at Stage B):*
  - **Physical information adequate on SELECTION.** With every contact-valid SELECTION view precision-qualified (2,048 / 4,096 samples per slot), the camera-independent 16×16 × 8×8 sub-bin joint table and its CAR-blend form pass the frozen Stage A rule (46 and 45 of 48 views; near bias +0.45 %; R7 passes).
  - **Not compressible into the existing CARM ladder under the frozen rule** (STOP_COMPRESSION_INADEQUATE): only the 15-coefficient hat5x3 meets the static criteria, and its source-transfer ratio (1.326 > 1.25) fails. Post hoc, the geometry-only within-bin modulation shows a light dependence beyond estimator noise; its size at full precision relative to the limit is not established.
  - **Not run:** independent compact oracle, learning, dynamic / source-reuse validation, R3 / R9 and cost. Any further step on this question is an owner decision.

Do not treat historical failures of the earlier intrinsic-K line as observed defects of the learned ER baseline. They are possible failure mechanisms and diagnostic controls. Do not convert the local ER success into a full-K, global-interreflection, dynamic-reuse or end-to-end superiority claim. GM2–GM4 are directional commitments, not automatically approved work.

## Integrated experimental frame reconstruction (owner decision, 2026-12-04)

- **Decision.** The independent Denoising Track is closed as an architecture-development branch. It is kept as historical evidence on branch `Denoise_Reconstructor`: not deleted and not obsolete.
  - Its qualified reconstruction infrastructure is now part of this branch as optional experimental modes of the shared runtime, with RAW as the native default ([Architecture](Architecture.md) §10).
  - Subsequent ECRO and reconstruction research proceeds on this one integrated pipeline, not on two independently evolving renderer implementations.
- **Policy carried forward.**
  - Experimental-integration readiness is separate from production adoption.
  - The reconstruction subsystem-cost criterion is an engineering qualification criterion, not an integration prerequisite.
  - Learned-reconstructor mechanism claims use training realizations as the inference unit (owner, 2026-12-02).
  - Historical verdicts are unchanged by the integration.
- **Not decided:**
  - production adoption;
  - the final reconstruction architecture (U, G and T are not designated);
  - the final spp operating point;
  - the ECRO-specific contribution;
  - dynamic-scene performance;
  - 10 / 15 / 20 ms frame-budget qualification;
  - external-baseline superiority.
- **Open questions, without priority:** the six limitations listed in [Architecture](Architecture.md) §10. Each further reconstruction mechanism, including C1 or temporal reconstruction, needs its own owner decision.

## Longer-term decisions, without implementation permission

- Resolve the complete physical quality floor and the shared angular/deformation response limitations before claiming learned integration readiness.
- Revisit rigid motion, local deformation, global bending/twisting and self-contact at each major design decision. Rigid material-frame evidence is conditional; the tested learned local-deformation recipes fail their complete response contract; global deformation and contact generality remain unestablished.
- Consider interpretable dependency discovery and optional learned scoring only after physical coverage and representation feasibility are established, with algorithm-only and oracle controls.
- **Deferred real-scene stress-test candidate (human direction, 2026-11-16; NOT an adopted capability or authorised batch):** First make spatial-relation changes usable in a dynamic scene: verify quality-preserving edit/update correctness and practical performance under repeated rigid motions, reporting **edit-to-first-valid-GI latency, sustained end-to-end frame time, latency tails and memory separately**. The owner's provisional *frame* budgets are **15 ms target, 20 ms acceptable if the fidelity/utility trade-off warrants it, 10 ms optimal**; these are research targets, not demonstrated results or a frozen future gate. Only after that prerequisite is supported, test (1) articulated hard-surface mechs with moving rigid parts, changing inter-part visibility and sharp interreflection; then separately add (2) fog, (3) water and (4) fire/volumetric emission, followed by a combined visual-effects scene. Use physically qualified references, stale/full-update controls and matched-quality performance; preserve failure cases. Rigid-part motion is a direct transport-reuse stress test, while participating-media scattering, time-varying refraction and volumetric emission may require new physical/representation ownership contracts—**do not presume coverage or expand the current GM1 mechanism/batch**. Any proposed scope or architecture change returns to the human decision boundary.
- Make quality-matched external comparisons, including TransGI, only after reference, workload and accounting alignment. Plan durations from measured costs; venue planning does not relax gates. A path-traced re-render is **not** a Neural Full Recompute. Any learned dynamic-update superiority claim requires an actually invalidated external neural representation and its native T1 rebuild/retrain/refit lifecycle, quality-matched to ReST-GI; if native T0-state reuse is valid, measure that separately. Compare Cycles/Mitsuba spp-dependent full-scene re-rendering under an additional, explicitly labelled cost axis. See [binding baseline-role contract](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md#mandatory-baseline-terminology-and-comparison-gate).

## Updating this roadmap

Replace the current frontier when a user direction decision changes it. **Do not record individual Worklog batches here** — no authorisations, results, verdicts, amendment histories or per-batch evidence lists. Those live only in [docs/worklogs/](worklogs/) and the batch's own protocol and plan. A newly proposed mechanism needs its own explicit decision.

The former batch program, resolved baseline prerequisites and chronological decision record are preserved in the [source archive](history/living_document_cleanup_2026-10-29/README.md).


### WL134C geometry-general camera execution

In the original CoFLO camera path, one ordered live-lane selection per optical order and one compiled receiver bin calculation preserve the
admitted optical workload. For B_SPH V0 at 512 × 512, BD reduced the resident complete frame from 2.430 to 2.345 s at 1 optical spp and
from 3.139 to 3.011 s at 32 optical spp. The native room and room-first budgets were held fixed. The rough control showed comparable elapsed
times. S128 and L132 preserve both historical 64-spp halves bitwise with their original physical verdicts. Host dispatch and interop remain
visible alongside real native traversal and learned response work. The complete-frame results remain above the 10–20 ms objective.
Integrated CoFLO deployment, larger layout sets and broader geometry coverage remain open. The changes are experiment-local execution candidates.
[WL134C worklog](worklogs/134C_WORKLOG_GEOMETRY_GENERAL_CAMERA_SIDE_EXECUTION_OPTIMIZATION.md).

### WL135 GPU-native optical execution compilation

A per-chunk optical event tape and compiled throughput queue preserve the frozen learned response and admitted paths. On B_SPH
at 512 × 512, equal uniform 1 spp changed camera median from 353.2 to 245.7 ms and full-frame median from 560.7 to 453.1 ms.
The historical mix gave 1,027.3 to 839.3 ms for the camera and 2,974.1 to 2,781.7 ms full. The tape and batched response
account for most of the reduction. Absorptive prism, moved sphere and the original lens witness qualify the tested geometry
interface. The WL132 D01 optical smoke preserves its event outputs on a physical surrounding carrier. The trained integrated
D3 path, fully device-native geometry scheduling and real-time complete frames remain open. Architecture verdict is partially
supported for the experimental execution scope. [WL135 worklog](worklogs/135_WORKLOG_GPU_NATIVE_OPTICAL_EXECUTION_COMPILATION.md).

### WL135A device-resident optical scheduling

The smooth camera scheduler now runs the existing boundary query and optical continuation state across multiple orders on
the device. With equal uniform 1 spp on B_SPH, the fixed G-to-S comparison changes the camera from 249.0 to 136.0 ms and
the full frame from 478.1 to 361.9 ms. The same schedule preserves prism, absorptive and moved states and the historical L132
witness. The WL132 optical interface passes a real physical-carrier control. Device event scheduling removes per-order host
control within the first optical excursion. Exterior continuation, the native room, materialization and rough execution remain
outside this compiled scope. The full-frame target and deployment remain open. The experiment-local candidate is partially
supported. [WL135A worklog](worklogs/135A_WORKLOG_DEVICE_RESIDENT_OPTICAL_SCHEDULING.md).

### WL135B GPU-resident continuation and frame composition

The scoped recorded Dr.Jit exterior loop and FP64 CUDA composition preserve the standalone family-resolved frame. At B_SPH
512 × 512, uniform 1 spp full validation changes from 402.7 to 211.5 ms and the historical mixed budget from 2,683.6 to
2,370.6 ms. The resident output preserves the same component arrays while omitting their ordinary host materialization.
The OptiX boundary still uses owned host staging. The trained WL132 D01 D3 comparison preserves all 205 component arrays
and the XRI record bitwise. Earlier optical scheduling supplies most of the integrated latency gain. Its per-vertex functional
continuation remains outside the standalone exterior compiler. Native Room and production throughput remain open.
[WL135B worklog](worklogs/135B_WORKLOG_GPU_RESIDENT_CONTINUATION_AND_FRAME_COMPOSITION.md).

**Execution track paused after WL135B (2026-12-17).** The completed execution candidates and their measured limits are available above. [WL136](worklogs/136_WORKLOG_FUNCTIONAL_RECEIVER_FIDELITY.md) returns to functional receiver fidelity with the original rendering path.
