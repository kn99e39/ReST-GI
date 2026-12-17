# Architecture — FNTO Dynamic Transport Reuse

**Current as of:** 2026-11-13. **Role:** current physical/representation contracts, candidate status and unresolved design decisions. See [document ownership](README.md).

## 1. Objective and design boundary

Maintain physically credible global illumination after geometry edits by preserving still-valid transport and rebuilding invalid transport at matched output quality. Compressing K serves this objective; compression alone is not the objective.

FNTO separates **intrinsic optical-domain transport K** from **editable free-space coupling C**. This document owns the current central contracts. [FNTO v0.1](FNTO_ARCHITECTURE_CONTRACT_V0_1.md) is the unchanged **historical design contract dated 2026-10-23**; its original “not implemented” status is a statement at that date, not today’s implementation status. Experimental candidates do not become accepted architecture merely by being implemented.

**Current status and human development decision (2026-11-10):** The **WL84 learned ER compiled closure is selected as the primary local-scattering development baseline**, with learned E retained as a cheaper comparison control. This is a **component-level starting point, not adoption as final FNTO K, global transport architecture, or production integration**. WL82–84 support physically constrained local material response, learned descriptor generalisation and limited rendering/GPU economics only within a coated-conductor family. Global directional interreflection, coupling/edit response and quality-matched dynamic GI economics with ER remain untested. FNTO's physical K/C ownership contract is retained; the representation and update mechanism beyond ER are open. Earlier WL59 F/S state reuse and WL41–80 negative results remain historical evidence for their own mechanisms, **not measured failures of ER**. The [roadmap](RESEARCH_ROADMAP.md#global-development-milestones--approved-direction-not-approved-implementation-batches) defines the milestone dependencies and GM1 as the next approved research direction, not an automatically authorised implementation batch.

**Updated global implementation decision (human, 2026-11-13):** Resume the **ECRO learned-global-transport lineage** as the central implementation base for GM1. This is a development-baseline choice, **not** acceptance of the WL86 frozen ECRO v0 result: its sharp/held-out fidelity failures, learned-flight under-transfer and unconstrained component-compensation concerns remain unresolved. The specific improved global representation, ownership partition, supervision and dynamic-update rule remain open research decisions. Preserve frozen learned ER for local scattering, and keep EXP/C3UR as learning-free explicit transport comparators/diagnostics rather than the global method to be published. Later X1-style first-gather findings constrain information preservation but do not justify converting the project to explicit GI. Physical K/C ownership and the learned-dynamic-reuse scientific objective are unchanged. No successor experiment is authorised solely by this decision.

## 2. Physical transport ownership

**CoFLO integration direction (owner decision, 2026-12-18).** WL130B is the current CoFLO development baseline. Scene-level integration composes local learned responses through geometry-dependent coupling and retains response-specific transport representations, including optical atoms and functional opaque ports. WL132 is a historical integration candidate and a source of compatible scene infrastructure. The [WL137 contract](plans/WL137_COFLO_INTEGRATION.md) specifies the experimental implementation. Any adoption requires separate qualification.

An optical domain is a connected material/medium region or a local surface interface. Authoring objects and optical domains are different partitions.

- **K** maps spatially and directionally varying boundary incidence to outgoing response at the first exit into free space. It owns local surface response, transport inside the medium, internal scattering and transmission.
- **C** maps an outgoing boundary event through editable free space to the next boundary entry. It includes exposed same-asset and same-domain exit/re-entry paths.
- External illumination enters as a current incident boundary field. Direct and C-mediated incidence use the same intrinsic response rule; no source-identity or direct/indirect response branch is required. The rule models material/medium response to the current spatial/angular incident field, not a memorized X/Y reflection or a fixed irradiance image. Sharp specular/glossy response demands sufficient directional information; glossiness controls angular selectivity, not inherently the strength of C coupling.

The current physical reference for the canonical medium fixtures is the path-history-independent homogeneous RTE volume model, not the historical object-scoped Burley target. A single recursively applied K cannot silently absorb the renderer’s different observed/interior-vertex semantics. Evidence: [reference-semantics attribution](worklogs/51_WORKLOG_FNTO_TRANSPORT_OWNERSHIP.md) and [physical reference contract](worklogs/53_WORKLOG_PHYSICAL_INTRINSIC_TRANSPORT_REFERENCE.md). This reference choice is not a claim of full-material or production validation.

Every path segment has exactly one owner. Object identity must not freeze exposed interreflection or merge editable air transport into K. Internal response must not be gated by visibility of the output point to a direct source.

## 3. Boundary interface and coupled solve

For each domain a:

```text
i_a = e_a + sum_b C_ab(G_current) b_b
b_a = K_a(G_intrinsic, material)[i_a]
```

Boundary fields retain material-coordinate position, incoming/outgoing direction and physical flux/radiance normalization. Source and receiver mappings conserve area-weighted flux and respect current normal/tangent frames. Near-contact spatial information must survive both sides of the K/C interface.

At fixed geometry/state, K is linear, nonnegative and passive. Scattered and unscattered (ballistic) contributions are distinct path families. Camera readout accounts for both without adding the ballistic contribution twice. Repeated composition must remain stable under admissible incident fields. These are requirements, not a claim that the existing learned kernels satisfy them. Evidence for the directional, near-contact and readout requirements: [directional interface](worklogs/46_WORKLOG_FNTO_DIRECTIONAL_INTERFACE.md), [angular information limit](worklogs/47_WORKLOG_MINIMAL_DIRECTIONAL_NONLOCAL_SMOKE.md), [spatial interface and ballistic readout](worklogs/55_WORKLOG_SPATIAL_INTRINSIC_K_INTERFACE.md).

### Current local-scattering foundation (development only)

The frozen **learned ER** rule maps material descriptors to a compact reciprocal/passive local scattering closure with `eval`, `sample` and `pdf`. Its material-frame behavior is the local input/output interaction **inside** an optical domain's response; it is **not** a spatially nonlocal operator, precomputed global interreflection field, or a replacement for the boundary-field interface. Apply it consistently to direct and coupled incident directions. Preserve the WL83 corrected numerical runtime and the WL84 checkpoint/scene provenance; compare with the historical C0 and learned E controls where appropriate.

For the next GM1 study, distinguish (a) the original layered-material physical path-tracing reference, (b) **frozen ER with full path tracing** as the local-approximation ceiling, and (c) the proposed global mechanism using the same frozen ER. A T0/T1 signed-change or quality improvement is not attributable to a new global mechanism without that distinction. Future modifications to ER require a new, separately justified hypothesis, not silent tuning inside a global-transport batch.

## 4. Parameter, state and radiance ownership

| Component | Meaning | Geometry-edit behavior |
|---|---|---|
| Reusable rule parameters | Source-independent intrinsic material/medium response | Fixed across the supported edits; no post-edit retraining |
| Geometry-dependent intrinsic state | Information required to apply K on the current intrinsic geometry | Preserve only with a valid dependency/correspondence certificate |
| Cached transport coefficients | Computed coefficients derived from rule and geometry state | Invalidate with their actual dependencies |
| Free-space state | Current visibility, directions and transport relations for C | Update for affected editable air paths |
| Incident/outgoing radiance | Response to current external and inter-domain illumination | Recompute through the current coupled solve |

A rule/state split inside K is a research hypothesis, distinct from physical K/C ownership. No particular learned state representation or selective-update algorithm is adopted here. Reusing network weights is different from preserving computed transport state. Source-swap response correctness at fixed geometry is necessary input-generalization evidence, not evidence of selective geometry-state reuse or update savings.

Runtime rule/state inputs exclude target K, reference images, source-object identities, pose-specific oracle lookups and baked final radiance. Different sources are represented by different incident fields.

## 5. Geometry changes and validity

Rigid motion preserves intrinsic state only when intrinsic geometry/material are unchanged and directions/correspondence are transformed consistently into the material frame. Free-space coupling and solved illumination can still change.

### Transform-invariant patch parameterization (owner contract)

The persistent spatial carrier and the functional transport representation must have a pose-independent surface domain. Under a rigid edit (x' = R x + t), the same material surface point must retain its semantic patch identity, support and functional coordinates: psi_{G'}(R x + t) = psi_G(x). Directional coordinates and local frames must co-transform under R; basis functions, integration measure/node masses and semantic coefficient addresses remain compatible with the same stored coefficients (up to an explicitly defined lossless correspondence). A change in world position or orientation alone must not invalidate the coefficient representation, require repartitioning, or force coefficient reprojection/refitting merely to recover correspondence.

This is the required meaning of the current patch-fitting direction, **not adaptive resolution or mesh-topology segmentation**. Mesh-local, UV, texture-space, object-local spatial or other surface parameterizations are admissible if they meet the contract, including a qualified existing carrier. Patches need not follow mesh edges, seams, triangle boundaries or connectivity boundaries. No particular patch count, allocation rule, basis dimension, chart algorithm or coordinate system is prescribed. UV overlap, chart ambiguity, surface/side/medium ownership and numerical correspondence must be handled where relevant; changing from a world grid to another coordinate system is not by itself proof of validity.

Distinguish three independent claims:
- **Representation persistence:** previously stored coefficients still refer to the same physical support and basis after a rigid edit.
- **Transport-value validity:** incident/outgoing coefficients, including post-Single-Flight state, may change when illumination, visibility, coupling, sender state or the actual response operator changes. Reuse only certified-valid values; update affected contributions using the current physical state. A preserved address is not proof of a preserved radiance value.
- **Generator reuse:** learned weights and computed factors are distinct. Geometry-dependent message passing, global context and higher-order dependencies may invalidate otherwise persistent patch-local values; frozen-factor evidence does not establish reuse with the actual updated generator.

The carrier/coupling interface must preserve joint endpoint correspondence and physical integration measures. A selective update must match same-architecture full recomputation at the edited state under the declared numerical and fidelity contract. Evaluate representation-induced invalidation separately from physically necessary invalidation, including stationary receivers and changes of intervening occluders; account for actual coefficient/transport updates and complete lifecycle costs, not only patch-ID retention or relation-ray counts. Preserve structural fidelity. Non-rigid edits, scaling, topology changes and runtime repartitioning require separate correspondence/state-transfer contracts.

See the [spatial-carrier research direction](RESEARCH_ROADMAP.md#pose-invariant-carrier-and-relation-track). This is a design requirement, not evidence of adoption of a particular carrier or an authorisation to launch a batch.

Non-rigid edits can alter nonlocal intrinsic paths. Geometric locality does not establish transport-state validity. Invalidation must include dependencies through unchanged endpoints and edited intervening geometry; it must not assume sparse, local or low-rank changes. Missing validity information requires conservative invalidation or a full rebuild.

The long-term design must accommodate rigid motion, local deformation, global bending/twisting and self-contact. Self-contact can change interface topology and domain ownership. Supported cases must have explicit correspondence and validity semantics rather than an implicit non-rigid reuse claim.

## 6. Full and selective execution contract

Full reconstruction F and selective update S **inside ReST-GI** use identical rule parameters, physical inputs, output interfaces and fidelity requirements. F rebuilds all relevant geometry-dependent state. S preserves certified-valid state and rebuilds every invalidated component. Neither policy receives privileged target data. **This same-rule F/S state rebuild is NOT the external Neural Full Recompute baseline**: for 8DNA/RNA, external neural full recomputation means T1-specific learned-representation retraining/refit/rebuild when that owned representation is invalidated. Cycles/Mitsuba path tracing remains an independent physical reference or separately labelled re-render cost. Native no-retraining reuse is a separate comparator. The [binding baseline-role contract](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md#mandatory-baseline-terminology-and-comparison-gate) controls Agent comparison prompts and prevents the WL69–70 terminology error; neither Worklog measured neural T1 rebuild superiority.

Selection, dependency maintenance, reconstruction, normalization, cache preparation, K/C application, coupled solving and readout belong to the relevant lifecycle cost. A state update that is cheaper only because it produces an unacceptable response does not satisfy the architecture objective.

## 7. Separate reconstruction baseline

Surface-Owned complete-unit reconstruction remains a distinct baseline. A unit owns its complete parameter set; rebuilding one unit preserves every other unit's parameters. Shared mutable parameters constitute an explicit coupling. Parameter preservation, output preservation and physical validity are separate properties.

This baseline reconstructs learned owned models; FNTO seeks reusable response rules with current transport state. Their update semantics must not be combined silently. Preserve exact ownership and declared output-influence/composition support, including any partition-of-unity blending. Evidence: [ownership](worklogs/32_WORKLOG_RNA_SURFACE_OWNED_TRANSPORT_UNITS_BATCH1.md), [composition](worklogs/34_WORKLOG_SURFACE_OWNED_BOUNDARY_ATTRIBUTION_AND_PU_COMPOSITION.md), [physical-edit reconstruction](worklogs/37_WORKLOG_ORACLE_SELECTIVE_RECONSTRUCTION_DIFFUSE_LEGO.md) and [seed replication](worklogs/38_WORKLOG_B4_SEED_REPLICATE_SELECTIVE_VS_FULL.md).

## 8. Candidate and architectural direction status

These are current dispositions with brief rationale, not a new adjudication. Worklogs own their complete measured scope and verdicts.

| Direction or candidate | Current disposition and rationale | Evidence / design |
|---|---|---|
| **Learned ER local material closure (WL82–84)** | **PRIMARY LOCAL DEVELOPMENT BASELINE** by 2026-11-10 human decision. Component-level learned, passive, reciprocal local scattering qualified on one coated-conductor family; not adopted as global K, final method or production feature. Learned E retained as local economy control. **Error attribution (WL104B):** <br>• *Supported:* the residual WL84 scene error against the layered BSDF is a lobe-profile (angular-shape) error. It is carried mainly by E1 and by E2 at grazing, and appears equally in the per-material direct fit, so it is a qualified closure-family / fitting-objective limitation. <br>• *Ruled out:* compiler / runtime, renderer, target and reference causes. <br>• *Unknown:* whether the family itself or the fitting objective is limiting. <br>• *Identifiability (WL104H, diagnostic):* the 64-parameter family has exact gauge directions (softmax shift; per-channel attenuation-knot scale ≡ Lambert + inner amplitude scale), and fitted states contain near-duplicate lobes. Lobe- and parameter-group-level attributions are therefore not unique, and no unique internal component of the lobe-profile error was isolated. The WL104D C − A change is an outer-group change. <br>• *Research status (WL104I, candidate only, not adopted):* a gauge-free 58-parameter chart (ER-v1-GF) reaches exactly the same response family and kept fidelity under matched refits, with no demonstrated training benefit. The frozen identifiability rules failed numerically, and the decision is pending human review. Native-sampler audit: the runtime sampler occasionally accepts a draw with wo.z = 0 (≈ 2e-7, also in historical R0). <br>• *Cross-incidence sharing (WL104J, diagnostic oracles only, verdict INCONCLUSIVE):* letting the existing 7-GGX amplitudes, and then also the lobe shapes, vary per incident-angle group removes about 36 % and 46 % of the held-out angular el1 of a matched shared fit. The effect is reproducible across starts, halves and nearby incidences. These oracles are non-reciprocal and use 4–8× the parameters; this is approximation headroom, not a valid BSDF or a capacity bound. The amplitude-vs-shape attribution is not qualified (the synthetic amplitude control failed through chained shared-parameter compensation), and more than half of the error, mostly tail angular shape, remains with both relaxations. No redesign is implied. <br>• *Reciprocal per-component gates (WL104K, candidate ER-v1-SDM, not adopted, verdict INCONCLUSIVE):* multiplying each of the 8 ER terms by a symmetric 5-knot gate q_j(μi)q_j(μo) in [0, 1] keeps reciprocity and passivity (verified) and, with joint fitting, lowers held-out angular el1 by 52 % (development) and 59 % (held out) against the matched shared fit. 47 % of that is beyond one shared gate. The gain is consistent over materials, starts, halves and transfer directions. The frozen optimization rule failed for P (still converging at 12k steps), so the gain labels are INCONCLUSIVE and the scene stage was not run. Sampling and pdf for a gated response are not designed. Adoption, a converged re-fit or scene validation is an owner decision. <br>• *Follow-up (WL104K-A, diagnostic):* A matched 12k-step extension leaves the angular gains unchanged (≤ 0.16 pp), but P still fails the convergence rule (83 %). Scene utility is stable in iid_1 and iid_159 but start-dependent in hard_1. Two of four equally good fits overshoot the mirror-peak height by a few percent, which dominates squared image error in a handful of highlight pixels, while energy-weighted angular error falls. Integration justification: UNRESOLVED. Adoption: NOT READY (no gated sampler / pdf). *(WL104K-B, fitting-only investigation, [worklog](worklogs/104K-B_WORKLOG_BOUNDED_FITTING_INVESTIGATION_ER_V1_SDM.md)):* With the representation unchanged, a region-normalised core+shoulder objective halves independent angular peak error in every start but costs +10 % el1 / +54 % albedo error and worsens 3 of 5 scenes; refined angular coverage leaves peak error unchanged (scene effect mixed); projected L-BFGS stalls on the L1 kinks; no change makes peaks start-stable (best −18 %); dev-criterion start selection improves images in 3 of 4 resolved scenes without predicting angular peak error. All angular labels UNQUALIFIED (O0 batch-size reproduction rule; Amendment 1 NOT_CONSISTENT). Representation adequacy UNRESOLVED; not adopted. *(WL104K-C, constrained fitting closure, [worklog](worklogs/104K-C_WORKLOG_CONSTRAINED_FIDELITY_FITTING_ER_V1_SDM.md)):* Baseline QUALIFIED (bitwise; the WL104K-B discrepancy is batch-shape gradient reduction only). A predeclared augmented-Lagrangian core refinement with per-probe preservation bounds preserves broad / albedo / shoulder / tail error on a new independent angular set but lowers peak error only 7 % (rule 15 %; same-compute control 0 %), regresses one scene (iid_159 TOTAL +5.3 %, post hoc consistent with removed signed e1 vs e2 / HIGH cancellation) and improves both new scenes slightly. In synthetic data the bounds exclude the exactly representable truth (31 / 36 units, via per-probe albedo), so no capacity limit is isolated. Fitting-only joint peak-plus-preservation: NO under tested conditions; representation adequacy UNRESOLVED; not adopted. | [representation](worklogs/82_WORKLOG_INCIDENT_ENERGY_VS_REFRACTION_ANGULAR.md), [compiler/runtime](worklogs/83_WORKLOG_LEARNED_COMPILER_RUNTIME_UTILITY.md), [rendering qualification](worklogs/84_WORKLOG_RENDERING_QUALIFICATION_UTILITY_CLOSURE.md), [component ablation](worklogs/104H_WORKLOG_CERTIFIED_ER_COMPONENT_ABLATION.md), [gauge-fixed A/B](worklogs/104I_WORKLOG_ER_V1_GF_GAUGE_FIXED_AB.md), [sharing ablation](worklogs/104J_WORKLOG_CROSS_INCIDENCE_PARAMETER_SHARING.md), [symmetric gates](worklogs/104K_WORKLOG_RECIPROCAL_PER_COMPONENT_DIRECTIONAL_MODULATION.md), [closure / scene attribution](worklogs/104K-A_WORKLOG_OPTIMIZATION_CLOSURE_AND_SCENE_CONDITIONED_FIDELITY.md) |
| Complete-unit Surface-Owned reconstruction | Separate reconstruction baseline; conditional physical-edit evidence on limited coverage, not general dynamic validity | [physical edit](worklogs/37_WORKLOG_ORACLE_SELECTIVE_RECONSTRUCTION_DIFFUSE_LEGO.md), [replication](worklogs/38_WORKLOG_B4_SEED_REPLICATE_SELECTIVE_VS_FULL.md) |
| Intra-model feature masking | Rejected as the main ownership route for the tested jointly owned model; not a test of complete-unit ownership | [negative control](worklogs/30_WORKLOG_ORACLE_SELECTIVE_REFIT_FEASIBILITY_8DNA_TEASET.md) |
| SPT-1 | NOT SUPPORTED; free-space-only low-bandwidth state lacks required internal transport. No SPT-1-plus-SSS patch is adopted | [evaluation](worklogs/39_WORKLOG_SPATIAL_PERSPECTIVE_TRANSPORT_FACTORIZATION_SPT1.md) |
| FNTO v0.1 / r1 | NOT SUPPORTED under their respective protocols; coupled instability and then intrinsic fidelity failure prevent adoption of those recipes | [v0.1](worklogs/41_WORKLOG_FNTO_V0_1_IMPLEMENTATION_AND_PHYSICAL_EDIT_VALIDATION.md), [r1](worklogs/42_WORKLOG_FNTO_VALIDITY_RESTORATION_R1.md) |
| K_k44P | Preserved corrected historical kernel recipe, not a validated current solution; directional-sender and reference-semantics limits remain | [correction](worklogs/44_WORKLOG_FNTO_K_SIDE_FIDELITY_ATTRIBUTION.md), [directional failure](worklogs/46_WORKLOG_FNTO_DIRECTIONAL_INTERFACE.md), [semantics](worklogs/51_WORKLOG_FNTO_TRANSPORT_OWNERSHIP.md) |
| Directional K/C interface | CONDITIONALLY SUPPORTED; needs accurate/passive queried sender directions and adequate glossy sampling, not a guarantee for frozen K44 | [interface evaluation](worklogs/46_WORKLOG_FNTO_DIRECTIONAL_INTERFACE.md) |
| DASQ / composable L0C and L1C | Not adopted; spatial aggregation improvement does not establish a convergent reference-consistent composition | [aggregation](worklogs/49_WORKLOG_YELLOW_SPATIAL_AGGREGATION.md), [composition](worklogs/50_WORKLOG_DASQ_COMPOSABLE_K.md), [attribution](worklogs/51_WORKLOG_FNTO_TRANSPORT_OWNERSHIP.md) |
| Learned inter-domain C | Tested replacement NOT SUPPORTED on cost and transition fidelity; no learned C is adopted | [evaluation](worklogs/52_WORKLOG_LEARNED_INTERDOMAIN_TRANSPORT.md) |
| Contact-adaptive K/C cells (CAK) | Not adopted; spatial-resolution requirement retained, but the candidate misses its complete accuracy/tractability contract | [evaluation](worklogs/55_WORKLOG_SPATIAL_INTRINSIC_K_INTERFACE.md) |
| Exact optical-domain selective oracle | Baseline for avoided work; full/selective equivalence does not establish physical GI quality or a learned speedup | [evaluation](worklogs/56_WORKLOG_EXACT_SELECTIVE_K_RECOMPUTE.md) |
| Fixed learned direct D / Rule–State R | Both recipes NOT SUPPORTED for integration; quality-matched runtime winner and abstract Rule–State superiority INCONCLUSIVE | [completed evaluation](worklogs/57_WORKLOG_LEARNED_INTRINSIC_K_RULE_STATE.md) |
| Dependency-certified persistent graph transport state (`intrinsic_state_reuse_v1`) | Not adopted; angular representation NOT SUPPORTED on the prospectively included sharp GGX probe. Candidate stopped before learned rule/F/S implementation; state correctness, fidelity and cost remain INCONCLUSIVE | [candidate plan](plans/INTRINSIC_STATE_REUSE_V1.md), [preflight closure](worklogs/58_WORKLOG_PERSISTENT_INTRINSIC_STATE_REUSE.md) |
| Actual persistent F/S (`persistent_intrinsic_FS_v1`) | TESTED, NOT ADOPTED; same-rule selective state matches full rebuild on tested local/rigid edits and saves limited raw work. Both policies fail required directional/deformation fidelity; quality-matched GI cost benefit is not supported for this recipe, and general viability remains INCONCLUSIVE | [design](plans/PERSISTENT_INTRINSIC_FS_V1.md), [evidence](worklogs/59_WORKLOG_PERSISTENT_INTRINSIC_FS.md) |
| Fixed-family directional-contrast supervision | NOT SUPPORTED under its fixed objective/label/budget contract; seen-pair loss improves but independently qualified held-out directional quality worsens. This does not falsify the general model class or every possible contrast objective | [component attribution](worklogs/63_WORKLOG_PHYSICAL_BALLISTIC_SCATTERED_ATTRIBUTION.md), [negative intervention](worklogs/64_WORKLOG_DIRECTIONAL_CONTRAST_SUPERVISION.md) |
| ECRO SSS near-contact HIGH representation (Mandatory SSS Gate, owner direction 2026-11-24) | **Gate NOT_RESOLVED; no candidate adopted.**<br>• *Supported cause:* the near-floor HIGH overbrightness is a projection/representation error. It is not caused by learning, LOW, semantics or sampling. Near-floor queries land 79–88 % on the eight lowest sphere patches, whose whole-patch mean is brighter than what the near floor sees.<br>• *Measured under qualified physics (WL112 contract v3):* at the 1270×64 and 2×2 sub-patch resolutions, no camera-independent measure meets the contact bands at every contact-valid view. The 2×2 étendue table meets the near-floor band but its cos weighting biases the flank negative. Post hoc on one fixture, a 4×4 uniform table meets both endpoints at all five views.<br>• *Semantics:* the contact-valid origin semantics is physically required at the tangency but immaterial at image endpoints.<br>• *Not established in WL112:* learned, static, cross-configuration and dynamic evidence.<br>• *WL113 (candidate only, not adopted):*<br>&nbsp;&nbsp;– Dense 4×4 uniform output is adequate as a physical oracle in independent configurations under the depth-matched historical contract.<br>&nbsp;&nbsp;– It is not adequate for the approved 3 % localisation and ring requirements: a residual remains within 10 cm of the support.<br>&nbsp;&nbsp;– The compact VHS ∪ MEDIUM support loses sphere-silhouette fidelity.<br>&nbsp;&nbsp;– A learned dense-4×4 ECRO (+5.8 % parameters, 17× table, generator 17.6 vs 2.6 ms) reproduces the oracle at contact configurations, with exact rebuild and revisit. It is biased (+0.01 to +0.016) at new positions and in lifted states.<br>&nbsp;&nbsp;– Every depth-6 representation fails at full depth through truncation (−7 to −17 % near).<br>• *WL114 (full-depth HIGH target, unchanged architecture; not adopted):*<br>&nbsp;&nbsp;– On this SSS family an effectively full-depth target is camera events 3–24: the share beyond event 24 is ≈ 4e-6.<br>&nbsp;&nbsp;– The full-depth dense oracle removes truncation, but its spatial residual is unchanged: contact +1.4 %, lifted 30–100 mm +3.5 %, R1L failing everywhere.<br>&nbsp;&nbsp;– The coarse table is +13 to +32 % over-bright once truncation is removed.<br>&nbsp;&nbsp;– Learned dense ECRO with full-depth supervision matches its target as well as with D6 supervision (table/noise ratio 1.04, two seeds). Near bias at contact moves from −11.5 % to +0.4 to +1.2 %. Inference cost is unchanged; target generation costs 2×.<br>&nbsp;&nbsp;– Frozen H1 verdict: INCONCLUSIVE. The lifted states fall short of the reduction rule by one view, because the D6 arm there benefits from signed cancellation.<br>&nbsp;&nbsp;– The approved 3 % contract still fails for the oracle and for both seeds.<br>• *WL115 (spatial representation; experimental, not adopted):*<br>&nbsp;&nbsp;– The full-depth dense-4×4 residual has two parts: a localised spatial deficit on the contact neighbourhood (the sphere-pole cap and the floor under it), and a broad +2–2.6 % angular-measure over-brightness (within-bin exit-direction variation on the contact patches). At 4×4 the two partly cancel.<br>&nbsp;&nbsp;– Bilinear reconstruction is worse than piecewise constant. A uniform finer grid is unnecessary: with an exact measure, 16×16 is spatially sufficient.<br>&nbsp;&nbsp;– Candidate CAR-16 adds 16×16 children on about 5 % of the 4×4 cells. The cells are selected by a continuous geometry-only proximity to another rigid object. The CAR-16 oracle removes 82 % of the R1L failing windows on independent views.<br>&nbsp;&nbsp;– Learned ECRO-CAR, against the matched dense B: R1L windows −64 / −71 %, innermost ring −45 %, lifted −36 / −37 %. Rebuild and revisit are exact, and R7 now passes in every sequence. Frozen H2 is INCONCLUSIVE: an off-target RMSE non-regression miss and the learned-excess rule missed by one view.<br>&nbsp;&nbsp;– The full 3 % contract still fails: 0 independent views pass, R4 fails, and the angular residual remains. Cost: generator +59 %, table +69 %, edit about 2×.<br>&nbsp;&nbsp;– Angular refinement (sub-bins on the contact patches: +2.4 → +1.0 % in the oracle) is outside the batch scope and is an owner decision.<br>• *WL116 (compact spatio-angular representation; stopped at Stage A, nothing selected or trained):*<br>&nbsp;&nbsp;– Camera-independent joint oracle on the CAR-16 support (16×16 cells × 8×8 within-bin sub-bins, nested): the bias classes fall with angular resolution (near +2.4 → +0.94 % at 4×4 sub-bins → +0.46 % at 8×8; innermost ring 3.6 → 1.5 %; lifted 2.2 → 0.44 %; R4 13 → 45 of 48 views; R7 passes).<br>&nbsp;&nbsp;– Frozen Stage A rule NOT ADEQUATE: the 8×8 table passes the full gate at 0 / 48 views (R5a silhouette RMSE and R1L fail); 4×4 sub-bins pass 19–22 / 48; the camera-conditioned table passes 8 / 8 capture views.<br>&nbsp;&nbsp;– Post hoc: the 8×8 failures scale √2 between half- and full-sample tables with ≈0 bias, i.e. estimator noise at n = 64 per slot; information adequacy is therefore undetermined, not refuted.<br>&nbsp;&nbsp;– Compression (CARM: CAR × geometry-only within-bin modulation), learned, independent, dynamic, source-response and cost stages NOT_RUN.<br>• *WL116A (oracle precision qualification at the same resolution; stopped at Stage A1, nothing decided, selected or trained):*<br>&nbsp;&nbsp;– Frozen outcome PRECISION_UNRESOLVED: at the ladder maximum N = 1,024 samples per slot, 7 of 8 pilot precision checks qualify; J16_8 window-noise P2 at F3_W0 is 0.519 % vs 0.5 %. No joint / form adequacy decision exists (the 48-view rule was not applied).<br>&nbsp;&nbsp;– Post hoc, four pilot views only (all WL116 failures): J16_8 and CARA8 pass the full original static gate at 4 / 4 views at N = 1,024 (0 / 4 at N = 64); R1L and R5a RMSE vanish with N while the near bias stays +0.5–0.7 %. Ka = 4 controls keep systematic R1L / R4 failures.<br>&nbsp;&nbsp;– *Current physical interpretation (not a decision):* the pilot evidence points to oracle estimator precision, not physical inadequacy of the Ka = 8 joint table, as the cause of WL116's stop. The historical WL116 label MEASURE_LIMIT_REMAINS_AT_TESTED_RESOLUTION is unchanged; joint adequacy on the full set, compression, learned, dynamic, R3 / R9 and cost remain NOT_RUN.<br>• *WL116B (precision-qualified continuation; stopped at Stage B, nothing selected, trained or adopted):*<br>&nbsp;&nbsp;– Precision qualified at all 48 contact-valid SELECTION views (2,048 samples per slot; F0 / F3 at 4,096). Frozen A3 = D_JOINT_AND_FORM_ADEQUATE: J16_8 46 / 48, CARA8 45 / 48 (need 44), near bias +0.45 %, R7 holds. Physical joint and form adequacy are therefore supported on SELECTION; the WL116 stop was oracle precision.<br>&nbsp;&nbsp;– Frozen Stage B = STOP_COMPRESSION_INADEQUATE: of the CARM ladder only hat5x3 (15 within-bin coefficients) meets s1–s4; its source-transfer s5 median is 1.326 > 1.25 (8 / 8 probe lights above). No rung meets s1–s5.<br>&nbsp;&nbsp;– Post hoc (descriptive): at matched noise the geometry-only modulation fitted under one light is 5–13 % worse under another light than an independent same-light fit, so a light dependence of the within-bin modulation is measured beyond estimator noise; the s5 statistic's own noise floor is 1.19 at J = 15 (half tables). Whether a noise-free s5 would pass is not established.<br>&nbsp;&nbsp;– Independent compact oracle, learned, dynamic, source reuse, R3 / R9 and cost NOT_RUN. CARM is not qualified.<br>• *Owner statement (WL118 brief, 2026-12-04):* SSS physical correctness is considered established at the precision-qualified explicit-oracle level (J16_8 / CARA8 on the SELECTION scope). The gate verdict above is unchanged: learned integration, dynamic and runtime requirements remain open; the current objective is quality-preserving optimisation. | [worklog](worklogs/112_WORKLOG_SSS_NEAR_CONTACT_RESOLUTION_GATE.md), [WL113](worklogs/113_WORKLOG_SPATIALLY_REFINED_HIGH_LEARNED_SSS_CLOSURE.md), [WL114](worklogs/114_WORKLOG_FULL_DEPTH_HIGH_TRANSPORT_LEARNING.md), [WL116](worklogs/116_WORKLOG_COMPACT_SPATIO_ANGULAR_HIGH_REPRESENTATION.md), [WL116A](worklogs/116A_WORKLOG_JOINT_TABLE_ORACLE_PRECISION_QUALIFICATION.md), [WL116B](worklogs/116B_WORKLOG_PRECISION_QUALIFIED_SPATIO_ANGULAR_CONTINUATION.md), [projection history](worklogs/101F_WORKLOG_ECRO_SSS_HIGH_PROJECTION.md) |
| Algorithmic spatial/directional discovery with optional learned scoring | Unvalidated design preference; no specific hierarchy or learned selector adopted. Candidate coverage and algorithm-only comparison required | [research constraints](RESEARCH_CENTRIC_TOPIC.md), [selection evidence contract](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md) |

A free-space radiosity solver, SH2-only Lambertian model, scene-baked monolithic radiance MLP or SPT-1 repair is not an interchangeable implementation of this contract. A genuine contract conflict must be reported before changing scope.

## 9. Unresolved design decisions

- **H2 — resolution-preserving functional transport (open candidate contract):** Can ECRO preserve and consume joint spatial-angular information across source encoding, local response, outgoing state, geometry coupling and incident-state readout without changing the native geometry addresses? See [H2 architecture contract and remaining questions](plans/H2_FUNCTIONAL_TRANSPORT_CONTRACT.md) for the restored original scope, preserved interfaces and bounded evidence requirements. ECRO remains the central implementation baseline; this candidate is not adopted, and no successor batch is authorized by the document.

- **GM1 — dynamic directional interreflection:** Which global spatial/angular transport representation and edit-update mechanism can preserve sharp glossy/specular and multi-bounce response under a rigid edit using frozen ER, with qualified T0/T1 response and measured end-to-end economics? One mechanism must be explicitly chosen before its experiment; none is selected by this baseline decision.
- **Component-to-global boundary:** ER's pointwise local response is qualified only for the tested material family. Nonlocal intrinsic transport, mixed materials, first-exit/boundary-port fields and composed multi-bounce error remain unvalidated with ER; do not silently infer them from WL84.

- **INCONCLUSIVE — learned K adequacy:** which spatial/angular representation and supervision can meet physical, directional and deformation fidelity while remaining passive under composed incidence? Passing algebraic constraints alone does not answer this.
- **INCONCLUSIVE — physically qualified persistent within-K reuse:** WL59 establishes F/S computational equivalence and small raw update savings on tested homogeneous-medium edits, while both policies fail complete fidelity and common geometry/ballistic/normalization work dominates. Whether a physically accurate K can support meaningful quality-matched complete-GI savings remains open; WL58's separate sharp-GGX limitation still applies to its own candidate.
- **INCONCLUSIVE — complete physical GI:** the oracle baseline’s residual physical error remains open. Exact F/S equivalence must not be promoted to reference accuracy.
- **INCONCLUSIVE — general edit coverage:** global bending/twisting and self-contact, changing domain topology and correspondence, and broader refractive/anisotropic or full-material regimes remain unvalidated. Rigid and local fixture evidence does not close these questions.
- **Material coverage and known physical-estimator limits (ECRO; coverage note, no contract change):**
  - *Covered by ECRO tracers:* opaque surfaces with learned ER / diffuse closures, and index-matched homogeneous media (internal scattering, ballistic transmission, Beer attenuation; WL100).
  - *No refractive dielectric boundary* is implemented in any ECRO tracer. LR3 runs with its glass removed.
    - An experiment-local complete estimator (`experiments/ecro_d01`, developed on branch `ecro_dielectric`) uses NEE + BSDF sampling with MIS, and emitter hits after a delta vertex.
    - It is qualified on the WL119A fixtures but is not adopted.
  - *Known estimator limit, measured on fixtures (WL119, filed as XDT, 2026-11-30):*
    - ECRO's physical LOW and its HIGH targets are built by NEE-only estimation, whose shadow rays treat a dielectric as an occluder.
    - It cannot produce the light-side-delta family: caustics, illumination transmitted through glass, the filling of glass shadows.
    - That family was 17–55 % of stationary-receiver radiance and 62 % of a background seen through a slab.
    - The mechanism is the same as WL93E's, for ideal-specular point-light NEE.
    - The original rules also end paths at every transmission, rough transmission included (WL119A).
  - *Event counting with dielectrics:*
    - Counting each delta interaction as an event (the current counting) puts glass-seen transport on back-face / interior addresses, which the front-hemisphere HIGH interface cannot represent.
    - Counting one entry-to-exit delta excursion as one event (R1; WL100 precedent):
      - is address-consistent for smooth glass on the WL119A fixtures;
      - is not address-consistent for rough transmission;
      - still moves an invisible (index-matched) interface's transport from LOW to HIGH.
    - It would change the LOW/HIGH contract and is not adopted.
  - *Representation limits (WL119A; physical oracle level; one sphere-in-room fixture family):*
    - The coarse 8 × 4 sphere layout misses receiver parity for smooth glass. A 32 × 16 sphere layout meets it.
    - The glass's own outer-surface tables and the higher-order caustic are inadequate on every tested layout.
    - The existing factorization does not fit the glass oracle tables at fixed geometry, and its source term does not encode the glass's first-event response.
  - *Contract and information attribution (WL119B; physical oracle level; sphere and lens fixtures; diagnostic, nothing adopted):*
    - Ownership: R1 is address-consistent for smooth glass, including controlled re-entry through a lens. Rough transmission needs the excursion-extended rule R1x. Restoring null semantics (R1n) costs about 12× R1's LOW block noise on the null object. No tested single counting rule is address-consistent on rough glass, null-invariant and economical at once.
    - Source: within the point-light dictionary span, the existing coarse source layout, estimated to convergence (s_conv), carries the direct-light first-event information (sphere linear decoder floor 0.027 [0.026, 0.028]; no material collision; the lens basis is weaker). The WL119A source-response discrepancy comes from the excursion operator's cell-uniform approximation (0.446), so the WL119A sentence above concerns the EXC term, not the source information. Room-reflected (E1-type) fields are not established.
    - Output: every tested glass-surface output layout (2,048 to 524,288 states) is inadequate at the sphere's floor caustic (decided under the WL119B Stage D support gate). Within-cell spatial averaging, within-bin angular averaging and their interaction all contribute.
    - Factorization (sphere only): at the WL119A output and under every tested input contract, the oracle first-event input included, fits meet the tolerance on the 128 training lights and miss the 32 held-out lights, at unconverged training ratios. No capacity limit is established. The output contract, unconverged optimization, the per-light coupling state and the E1 information scope remain confounds.
  - *Optical-correspondence read (WL120; physical oracle level; smooth glass sphere and lens fixtures; experiment-local `experiments/ecro_oc120`, nothing adopted):*
    - Candidate: a class-2 read at a smooth dielectric's exit state follows the object's deterministic optical correspondence (R and T Rᵏ T branches with Fresnel weights, one branch sampled) to a pre-image external ray, and reads the external field's outgoing radiance at that ray's hit. No glass boundary field is stored. With the exact external field it reproduces the class-2 reads on all 94 qualified ROI rows, so the WL119B glass-table losses come from binning the exit field, not from dielectric transport itself.
    - The information requirement moves to the external field at the pre-image hits. With the existing 25 cm room cells the read is inadequate at the sphere's floor caustic and ceiling and for through-lens receivers, where concentrated direct and dielectric-direct (caustic) radiance is cell-averaged. Uniform 3.125 cm cells suffice there: 27.9 MB in the ECRO slot form (the isotropic form is 64× smaller and holds only for Lambertian receivers). Selective or other refinements were not measured.
    - Within the frozen bounds (6.29 MB storage, 0.25 added rays per camera sample) no tested configuration is adequate. Exact traversal stores nothing for the glass but adds 0.305 rays per camera sample on the caustic view. Compressed first-order maps are adequate only from 73.4 MB and are inadequate with a 6.25 cm room field. Lens transfer is precision-limited.
    - The maps are source-independent and reusable under rigid motion (reused vs rebuilt within 4.0e-4). A light-side push through the exact correspondence forms a first-event dielectric input with lower error than the opaque control's own gather (object level, oracle radiance; no learned operator consumed it).
    - Contract gap (unmeasured): the read needs the external hit's complete outgoing radiance, whereas ECRO's HIGH at a receiver holds only events ≥ 3 and its direct is an explicit LOW term. How the direct and dielectric-direct parts would be supplied is open. Rough dielectrics are outside the candidate's response contract.
  - *Relationship-centric first-object transport (WL121; first-object transport only, physical construction; smooth glass sphere and lens plus an opaque Lambert control; experiment-local `experiments/ecro_rc121`, nothing adopted):*
    - Candidate: per input cell (object patch × incident-direction bin), branch group and room face, one stored relation: an affine landing map on the within-cell source coordinates plus a small Gaussian-mixture response. It is applied to each source ray and produces footprints on the room faces; no room grid or exit field is materialised.
    - Interface fact: the measured concentrated-transport advantage over the cell table needs the per-ray source list (surface point, direction, flux) at ECRO's own NEE budget. Fed ECRO's binned source s[N, 64], the same relations lose it. The per-source state is the ray list, larger than the binned state.
    - Coverage fact: the Gaussian-mixture response did not carry the Lambert (distributed) control at cell-table quality, with either source regime. Frozen architecture label CONDITIONAL.
  - *Continuous local transport operator (WL122; oracle projection on fixed geometry; smooth glass sphere and lens plus an opaque Lambert control; experiment-local `experiments/ecro_cl122`, nothing adopted):*
    - Candidate contract: on each object input cell (patch × incident-direction bin) an orthonormal joint spatial-angular Legendre basis; the input state is the flux-moment vector encoded from the source (no per-ray state); the output is irradiance moments on room cells; per (room cell, input cell) a block T = K G^-1. The constant basis is exactly the cell grid.
    - Interface facts: the operator is linear and source-independent; its higher-degree reconstruction is not positivity-preserving (negative flux measured); composition carries fixed-size coefficient states without ray expansion.
    - Coverage fact: single-event matched-byte advantage over grid refinement measured, but concentrated → distributed composition did not keep it (frozen Stage B outcome STOP).
  - *Not measured:* whether a learned operator can represent dielectric transport (WL119A stopped before learning; WL119B kept learned feasibility not admitted; WL120, WL121 and WL122 ran no learned operator), and dynamic frozen-weight response. Dielectric support is not a validated capability and must not be inferred from Mitsuba's native BSDF support.
  - Evidence:
    - [WL119 worklog](worklogs/119_WORKLOG_DIELECTRIC_TRANSMISSION_FEASIBILITY.md) (filed as XDT);
    - [WL119A worklog](worklogs/119A_WORKLOG_DIELECTRIC_TRANSPORT_COMPATIBILITY_AND_REPRESENTATION_FEASIBILITY.md), with the main-integration dependencies in its §14;
    - [WL119B worklog](worklogs/119B_WORKLOG_DIELECTRIC_TRANSPORT_CONTRACT_AND_INFORMATION_SUFFICIENCY.md);
    - [WL120 worklog](worklogs/120_WORKLOG_OPTICAL_CORRESPONDENCE_DIELECTRIC_REPRESENTATION.md);
    - [WL121 worklog](worklogs/121_WORKLOG_RELATIONSHIP_CENTRIC_TRANSPORT_REPRESENTATION.md);
    - [WL122 worklog](worklogs/122_WORKLOG_CONTINUOUS_LOCAL_TRANSPORT_OPERATOR.md).
- **Runtime execution of the existing ECRO family (WL117, 2026-12-01; execution contract, no representation change, nothing adopted):**
  - *Shared optimised runtime.* This is an experiment-local implementation in `experiments/ecro_rt117`, qualified as an exact execution mechanism; it is not an adopted architecture. It consists of:
    - frozen Dr.Jit programs with explicit inputs;
    - GPU-resident relation state;
    - GPU source reduction;
    - DLPack table hand-off;
    - an image kept on the device;
    - an exact generator re-organisation: mask-free form factors, cached gather indices, a first layer split by linearity, and compiled fp32 head rows (no TF32), with optional CUDA-graph replay;
    - GPU readout-table assembly for dense 4×4 and CAR-16.
  - *Verified exact.* Within the frozen tolerances (tables ≤ 1.3e-7 rel L1; frames bitwise or ≤ 1e-7), on the same machine, for: coarse ECRO on LR3 (WL114C VDEN) and the scene86 workloads; dense 4×4 and CAR-16 on the SSS fixture.
  - *Reuse contract of the current operator.*
    - Camera change: the table is reused.
    - Source change: factors are reused (linear in the source).
    - Geometry change: all factors are regenerated. Every message-passing round aggregates a global mean over all patch tokens, so no exact selective factor update exists. This full generator evaluation is the floor of an exact geometry update (architecture-dependent cost).
  - *Remaining measured cost* (RTX 5080; raw frames, no denoising). LR3 640 × 360 at 1 spp:
    - static frame 0.65 ms;
    - source update 6.4 ms;
    - same-geometry full recompute 16.0 ms, of which the generator is ≈ 12 ms.
  - *Where the generator cost comes from.*
    - The directional heads are the largest part, ≈ 6.4 ms. They scale linearly with patches × bins, so their cost depends on the representation.
    - The dense all-pairs form factors and message passing grow superlinearly (exponent 1.26–1.41 over 2.8k–11.4k patches).
    - An exact sparse alternative is slower at LR3 density.
    - At N = 1,270, selective relation update is slower than a full rebuild.
  - *Not established:* LR3 geometry updates, physical adequacy, and the 10 / 15 / 20 ms objectives for a qualified dynamic LR3 workload. Unresolved implementation questions: fused head kernels, a cheaper exact sparse build, cold start, and the eager F3 edit preparation.
  - Evidence: [WL117 worklog](worklogs/117_WORKLOG_ECRO_RUNTIME_OPTIMIZATION_AND_COST_ATTRIBUTION.md).
- **Geometry-update reuse of the ECRO generator (WL118, 2026-12-04; evidence only, nothing adopted):**
  - *Dependency (code-traced):* every message-passing round adds a global mean of all patch tokens before a SiLU, and the relation is dense (each patch's 512 rays reach ~18 % of the patches at N = 1,270). On actual edits 54–98 % of the relation rows change and every token changes, so every head and table row depends on the edit.
  - *Exact reuse:* only the geometry-invariant token inputs (no measurable gain) and an exact geometry-state memo on revisits (equivalent; median 0.50–0.86 × F only on exact revisits, p90 1.02–1.08 × F from misses; criterion not met).
  - *Approximate reuse:* token-gated head reuse is not admitted. No threshold keeps the additional table error within 5 % of the edit's response on the development edits, and where it nearly does, 90–100 % of the head rows are re-evaluated.
  - *Bound for any generator-state reuse (RTX 3090, 512² × 1 spp):* generator + apply = 1.5 of 9.2 ms (N = 1,270) to 17 of 32 ms (N = 11,430). Further savings on the geometry-edit path would need a different generator dependency structure or a cheaper evaluation of the same operator; that is an owner / architecture decision, not authorised.
  - *Not run:* LR3 edits (no workload; patches re-partition when an object moves), refined end-to-end edits (eager preparation 47–241 ms dominates the 13–21 ms refined generator).
  - Evidence: [WL118 worklog](worklogs/118_WORKLOG_GENERATOR_DEPENDENCY_AND_INCREMENTAL_TRANSPORT_EVALUATION.md).
- **OPEN (owner decision) — SSS near-contact HIGH output resolution:** should the learned HIGH output adopt a finer sub-patch representation (4×4, or adaptive on the near-contact sphere patches) as a new hypothesis? A predeclared 2×2 is insufficient. The uniform vs étendue measure choice also reverses with resolution. Required evidence: an independently frozen evaluation and a learned decoder, under static and dynamic contact changes.

  WL113 measured this.
  - **Remaining owner decisions:**
    - contact-scale resolution below 4×4;
    - learned generalisation at new and lifted positions;
    - how transport beyond depth 6 is owned. Full-depth 3 % cannot be met by any depth-6 HIGH table.

  WL114 measured the depth question on the SSS family (H1 INCONCLUSIVE; candidate not adopted).
  - Full-depth (≤ 24-event) supervision of the unchanged architecture removes the truncation at contact.
  - It leaves the spatial residuals and a smaller learned excess at lifted / new positions.
  - **Remaining owner decisions:**
    - near-support spatial resolution or projection (R1L, R4; present in the full-depth oracle);
    - the lifted-state (30–100 mm) dense-oracle over-brightness;
    - whether to adopt full-depth HIGH ownership;
    - whether to run LR3 Stages B–E on LabServer69. On LR3 an effectively full-depth target needs K ≥ 48–64; the ECRO Mitsuba 3.5.1 stack cannot load LR3 on the local RTX 5080.

  WL114A ran the LR3 learned stages locally on a Mitsuba 3.6.4 adapter port.
  - The frozen H1-LR3 verdict is NOT EVALUABLE: the D6 arm collapsed in both seeds.
  - The trained full-depth arm (K* = 96) matches its oracle and Ref-65 closely (0.0157 GI LDR RMSE). This is descriptive only.
  - **Owner decision:** whether to investigate the early-training collapse.
  - *WL114C (suffix; stabilised loss weighting, no architecture change; nothing adopted):*
    - VDEN raises the OWN per-light denominator floor from 0.05 to 0.5. Zero cells stay supervised and the targets are unchanged.
    - **Stability:** VDEN trains all 6 runs stably for 24,000 steps (3 seeds, matched D6 / full-depth pairs).
    - **Depth comparison:** H1-LR3 SUPPORTED in all 3 pairs. Full-depth GI LDR RMSE vs Ref-65 is 0.0157–0.0160 vs D6 0.102; the D6 oracle is 0.0999.
    - **Reproduction:** WL114A's full-depth quality is REPRODUCED on 3 / 3 seeds (learned vs oracle 0.0028–0.0033).
    - **Dark regions:** image-level dark fidelity is preserved and there is no structurally dark leakage. Table-level low-positive per-cell error rises (0.19–0.21 vs 0.15), and one arm misses the frozen D2 limit by 1.5 %.
    - **Eligibility:** the recipe is NOT ELIGIBLE under the frozen rule. Adoption, the canonical recipe and runtime / dynamic validation on LR3 remain owner decisions or are not run.

  WL115 measured the spatial question (experimental CAR-16 / ECRO-CAR; nothing adopted; gate NOT_RESOLVED).
  - Contact-adaptive spatial refinement removes most of the localised error and the dynamic tracking overshoot. This holds for the oracle and for learned ECRO.
  - The remaining error is the angular (direction-bin) measure on the contact patches.
  - **Remaining owner decisions:**
    - whether to test angular refinement on the same geometric support as a new hypothesis;
    - whether the off-target cost of the refinement head is acceptable;
    - R3 (equal time) and R9 (radius / medium) remain NOT_RUN.
- **Contract version boundary:** current reference semantics, explicit ballistic readout, near-contact spatial requirements and geometry-state invalidation are later requirements, not retroactive contents or validation of v0.1. A materially different detailed learned implementation needs an explicitly versioned successor design if adopted; the present candidate plan is not that adoption.

## 10. Experimental frame reconstruction (optional; integrated, not adopted)

**Status (owner brief, 2026-12-04).** The qualified reconstruction infrastructure of the Denoising Track is part of this branch as **optional experimental modes** of the shared ECRO runtime. The integration record is [WL118A](worklogs/118A_WORKLOG_DENOISING_TRACK_EXPERIMENTAL_MAIN_INTEGRATION.md).
- The independent Denoising Track (branch `Denoise_Reconstructor`) is closed as an architecture-development branch. It is preserved as historical evidence.
- U, G and T are not designated as the final ReST-GI reconstructor, and no final spp operating point is selected.
- Production adoption is not decided.

- **Terminology.**
  - *Frame reconstruction* is image-space, post-readout reconstruction of the native low-spp frame. It is distinct from F/S transport-state reconstruction (§6) and from Surface-Owned unit reconstruction (§7).
  - U / G / T / D are reconstruction-mode names. They are unrelated to T0/T1, to WL57's direct D (§8) and to the SSS-gate R-labels.
  - R1 is the ECRO primary-vertex table descriptor.
  - Denoising Track worklogs are cited as `WL<N> (Denoise_Reconstructor)`; their numbers are branch-local.
- **Ownership.**
  - The renderer owns:
    - the transport state, the native estimator and its RNG;
    - the tables and the LOW / HIGH / TOTAL composition;
    - the camera;
    - geometry, light and transport updates with their revisions.

    That is Main's `ecro_rt117` runtime, reached through the camera-input adapters of `experiments/ecro_rep117`.
  - Reconstruction owns only:
    - post-readout filtering;
    - guide and descriptor statistics;
    - its frozen checkpoints.

    It reads the native table read-only and never writes it. It does not modify the estimator. It reads no reference or evaluation data.
  - Guides are acquired on a fixed 4 × 4 sub-pixel lattice, never from the native random camera samples.
- **Modes and activation.**
  - RAW is the default. It returns the native (LOW, HIGH) frame. A RAW session creates no checkpoint, graph, guide or descriptor, and reads neither the checkpoint manifest nor the store.
  - The opt-in experimental modes are:
    - U: scene-independent CT-AK on SCF-9 plus material guides;
    - G: generic-transport TCK with the edir field;
    - T: ECRO-aware TCK with edir + R1.
  - D (T with deranged R1 correspondence) is a research-only control.
  - The ordinary pipeline holds at most one (mode, realization). Switching evicts the others.
  - Checkpoints and CUDA graphs initialise lazily on the first frame of a mode.
  - `release()` frees every reconstruction resource and returns to RAW.
  - Research comparison harnesses (paired arms, multi-residency) are separate from single-mode execution.
- **Interface and cache.**
  - The camera is an explicit frozen-program input. The adapters expose `(geometry_rev, transport_rev)`.
  - Guide and descriptor caches key on the exact camera record and these revisions, never on buffer addresses. One entry is kept per slot.
  - Invalidation: U on a camera or geometry change; G / T / D also on a light change, source update or full recompute. D also rebuilds its deranged table.
  - Supported state changes while a pipeline is attached are the adapters' own update calls. Main's lifecycle ops and direct table rewrites bypass the revisions and are unsupported.
  - Non-RAW outputs are CUDA-graph buffers, valid until the next frame of that mode.
- **Input and operator contracts.**
  - SCF-9 is a fixed-size, scene-independent surface-correspondence field. It is invariant to identity relabelling and to object count (WL115 (Denoise_Reconstructor)).
  - TCK (WL116 (Denoise_Reconstructor)):
    - a learned β ≥ 0 only lowers CT-AK logits through the descriptor relation;
    - kernels stay normalised, and β = 0 reduces to U;
    - the ECRO readout is a filtering relation, never an additive prior.
  - The fused execution must stay exactly equivalent to the WL116A (Denoise_Reconstructor) operator.
- **Validity.**
  - Reconstruction checkpoints are per scene; weight portability is not established.
  - They are qualified only for their native snapshots and estimators: SSS ECRO-CAR CAR1; LR3 VDEN F_10202, static, glass removed.
  - They are qualified only on the qualified runtime stack: the Main host RTX 5080, Mitsuba 3.9.1 / Dr.Jit 1.5.0, torch 2.8 with Triton.
  - Any change to the native checkpoints, table layout, estimator or guide semantics needs re-qualification.
  - Comparisons across native snapshots must attribute the representation change.
- **Code, checkpoints and regression duty.**
  - The qualified files are byte-identical copies of `Denoise_Reconstructor` @ `18d94c94`, listed in `experiments/ecro_recon_xri/integration/manifest_xri.json`.
  - The interface and activation policy are in `experiments/ecro_recon_xri/recon_xri.py`.
  - Checkpoint identity and training provenance are in `experiments/ecro_recon_xri/checkpoints/recon_checkpoints_xri.json`. The binaries are outside git.
  - The adapters re-implement Main's frame and state statements with the camera as an input. A future change to those statements in `ecro_rt117` must re-run the integrated RAW-equivalence regression (`experiments/ecro_recon_xri/protocol/xri_validation.json`).
- **OPEN (owner decisions; no mechanism prioritised).** Measured values are in the integration record.
  1. SSS geometry-edit first-frame re-recording.
  2. `gen117` recompile failure after a small number of distinct geometry states per process.
  3. Descriptor-acquisition cost, especially LR3 edir.
  4. Limited incremental utility of ECRO-native R1 on the coarse LR3 table.
  5. The TCK quality-performance budget failure.
  6. Existing U / G absolute-quality limits.

  Also retained:
  - the inherited Main reference-test failures (`test117_lr3` T3 / T8);
  - LR3 is static only;
  - the documented RAW-session residuals of the adapters: the reconstruction imports, LR3 `perm` and SSS `ALBF`.

No architecture decision or scientific verdict changes through document reorganisation. Superseded design detail and the pre-cleanup source versions remain in the [historical archive](history/living_document_cleanup_2026-10-29/README.md).
