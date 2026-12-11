# H2 — Resolution-preserving Functional Transport: architecture contract and open questions

**Current as of:** 2026-12-11 KST (WL126 physical port and composition evidence).

**Status:** open research hypothesis within ECRO; not an adopted representation, executable protocol, batch authorization, or successor to the central physical contract.  
**Authority:** [Architecture](../Architecture.md) owns the current physical/representation contracts; [document ownership](../README.md) governs changes. Historical evidence remains in the Worklogs.

## 1. Restore the original research question

H2 asks whether **a functional spatial-angular transport state can be carried, consumed, and composed across operators while preserving the original geometry addresses**, rather than whether a function can merely compress a discrete matrix. The owner prioritizes fidelity before compression. The target is learned reusable HIGH under geometry edits, not replacement with explicit path-traced HIGH or a separate long-term architecture.

For a boundary state z = (x, omega), the conceptual target is

    s(z_i) = sum_k alpha_k phi_k(z_i)
    Bq(z_o) = integral M_S(z_o, z_i) s(z_i) dmu_i
    E1(z_r) = integral C_G(z_r, z_s) Bq(z_s) dmu_s
    B_single(z_o) = integral M_R(z_o, z_i) E1(z_i) dmu_i

The original H2 diagram ends at E1; the receiver is the natural downstream closure needed to validate ECRO Event-3 rendering. M_S and M_R may share the intrinsic response rule where physically appropriate; separate symbols describe their interface roles, not a requirement to learn unrelated rules. These integrals specify physical semantics, not a requirement for dense quadrature at runtime.

A finite-dimensional candidate may represent outgoing radiance with basis psi and incident state with basis chi:

    b = T_S alpha
    e = C_F(G) b
    B_single(z) = R_F(z) e

The coefficient convention (expansion coefficients vs moments/dual basis), normalization, integration measure, units, coordinate frames and any Gram conversion must be explicit. No particular basis, rank, kernel factorization, or dense tensor is selected here.

One originally discussed boundary-aware representation was phi_(k,G)(z) = H(f_(k,G)(z)) g_(k,G)(z), where H is a region indicator, f defines a boundary, and g defines the response within a region. This is an example, not a mandated family. It must not conflate source-dependent visibility with a geometry-only cached basis. At fixed geometry the source-to-response map must be linear in incident field; for fixed emitter geometry, intensity scaling and independent-source superposition must hold. Light-position changes can change the incident field and visibility and require corresponding state updates.

## 2. Preserved contracts

- ECRO remains the main development baseline; preserve the existing local intrinsic-response/free-space coupling ownership (K/C, ER). Frozen reusable learned parameters must not become light- or pose-specific refits on evaluation edits.
- Preserve the native parent patch lattice (nominal 25 cm), 64 angular bins, equal-solid-angle partition, existing relation address map and eight relation rays per bin (512 per parent patch). A storage block may not merge or replace the 64 logical geometry addresses. Transport bases may span multiple bins or the entire patch without changing those addresses.
- Preserve existing relation discovery and physical free-space semantics. A functional transfer on the same addresses is an **open representation hypothesis**, not a claim that the existing scalar C_G arithmetic must remain unchanged forever. Do not change relation coverage, ray budget or partition without evidence that native support is a binding limitation and a separate owner decision.
- Keep physical LOW (camera events 1–2), existing Event-3 and native Q/P global-tail ownership, and historical CAR/native checkpoints as comparison anchors. Hold the global output fixed for the primary single-flight comparisons. This does not establish that the global-tail representation is adequate or that full end-to-end higher-order functional transport has been solved.
- Preserve source superposition, zero response, homogeneity, physically meaningful nonnegative radiance, relevant passivity/reciprocity requirements and edit/rebuild semantics. Signed basis coefficients are not themselves negative radiance. Do not hide errors by post-hoc clamping, changing event ownership, or substituting explicit HIGH.
- Fidelity first; still measure persistent/temporary memory, bandwidth, source update and geometry edit lifecycles, and end-to-end cost. The owner's eventual 10/15/20 ms ideal/preferred/acceptable targets are not a guarantee or an early compression gate.

## 3. Status and boundaries of existing evidence

| Element | Evidence / disposition | Remaining contract |
|---|---|---|
| Physical source acquisition | WL125B retained original visible atoms and their joint coordinates; exact-atom optical control supports acquisition on tested samples. Not a complete dielectric renderer. | Distinguish sampling/coverage from representation and operator loss. |
| Functional source | WL125B joint 7x7x3x3 positive hat moments and fused consumption support useful information preservation and algebraic linearity on tested cases. The sharp dielectric projected action remains inadequate. | Boundary-aware and sharp-footprint action accuracy, practical cost, and consumption by a more expressive operator. |
| Functional response kernel | WL125A B7 represents blocks of the logical 64x64 response without changing addresses. WL125B's four cosine-ring gains restrict each single-input-bin/channel ring to a fixed azimuth profile; the measured rank-one limit is not a general functional-kernel limit. | A source-independent linear operator that permits input-coordinate-dependent shifts/shape changes, not only ring gains. |
| Functional outgoing state Bq | WL125B exports native scalar Bq[patch,64,RGB]. Physical scalar-mean replay loses substantial variation on pinned stress rays. | A state encoding on the native patch support (bin-local or patch-wide) that allows distinct spatial/angular outgoing responses to remain distinguishable at actual relation queries. |
| Functional composition and E1 | WL125B uses original scalar C_G and scalar E1. Earlier WL122 and WL125 did test other functional composition families; neither establishes resolution-preserving full ECRO H2. | Transfer/evaluate/project on native relations with adequate incident-state information; qualify physical composition, support and bounded cost. |
| Receiver/readout | WL125B functional receiver directly consumes scalar E1; physical held fitting improves, but camera and matched removal tests do not support adoption. | A receiver that actually consumes the functional incident state, with source-independent response and actual held camera fidelity. |
| H1 / FSR9 | WL124 physical efficiency and WL125B mixed small effects do not qualify FSR9 for adoption. | Revisit only with a justified upstream state and matched CAR control; not a prerequisite to proving H2. |

**Earlier negative evidence must not disappear:** WL122 implemented fixed-size Legendre-moment coefficient composition on first-object/two-event optical fixtures, with negative reconstructed flux, costly oracle operators, and a STOP on concentrated-to-distributed composition. WL125 implemented positive boundary-aware coefficient communication and a learned SSS route using a one-plane basis, but grouped the native 64 directions into 16 coarse domains, contrary to the owner's intended addressing contract. It did not establish joint physical/compositional utility or camera non-inferiority. WL125A corrected the logical resolution for B7, not the full functional state interface. Thus functional composition has been attempted historically; the missing evidence concerns its **resolution-preserving ECRO form with sufficiently expressive source, sender and receiver**, not the first-ever coefficient composition experiment.

WL125B's integrated candidate and modular ablation do not support replacement: retain all A–H/frozen/matched results, including the scoped B7 sender-only reflection benefit, the receiver penalty, the lack of FSR9 near-contact benefit and the extra source-update cost. Preserve the useful source-atom and streamed contraction work; do not select ring-shared modulation as the final H2 mechanism. The LR3 transfer is no-refit and uses a contact proxy rather than an owner-validated pillar ROI. No learned dielectric path or external neural recompute superiority has been established.

## 4. Remaining architecture questions (not a task authorization)

1. **Functional source to functional outgoing response.** Can a bounded linear response family distinguish same-bin equal-energy source inputs and produce the correct change in outgoing position/direction, including shifted peaks and sharp footprints? Separate source acquisition/projection, operator family capacity, and training/optimization. Keep exact atoms and physical oracles as diagnostic controls, not runtime replacements for learned HIGH. The ring-shared rank-one restriction is specifically disfavored.
2. **Functional outgoing/incident interface and composition.** Can an adequate representation survive a physical flight on the original relation support? A candidate may evaluate outgoing functions at the actual source endpoints of existing rays, then accumulate incident basis moments at the receiver endpoints using the appropriate transport weights. This is a possible method, not a committed algorithm. Compare physical functional state to scalar-mean projection using pinned rays and independent reference halves; distinguish spatial loss, angular loss, their interaction, receiver projection, and sampling/coverage. With m ray observations an unconstrained discrete transfer block assembled from m outer products has rank at most m; eight rays per bin do not guarantee adequate recovery of arbitrary high-dimensional fields. Account for actual block support, coordinates, rank/conditioning, sparsity, variance and geometry-edit invalidation. Do not assume richer state alone fixes missing relations.
3. **Functional receiver and actual learned composition.** If the physical interface is adequate, can a learned intrinsic response consume it and produce accurate Event-3 radiance on held inputs, camera queries and geometry edits? Test correct physical incident inputs and sender-delivered inputs separately; frozen swaps diagnose compatibility, matched training/refit evaluates the candidate. Distinguish intrinsic response capacity from downstream readout and objective mismatch. Do not infer learned success from physical operator or algebraic PASS.
4. **Sharp support and broader material coverage.** Is a boundary-aware, sparse/local, or other compact basis needed to retain discontinuities and narrow lobes without state explosion? Dielectric concentrated footprints and distributed controls must both be considered; front-hemisphere/excursion and emitter/path ownership limitations remain separate open contracts. No event counting change, full dielectric integration or basis family is approved here.
5. **Spatial refinement and economics.** Once a meaningful upstream response exists, reassess CAR vs FSR9 with compatible geometry and matched controls. Measure the cost of the new state, generator, transfer, receiver and final rendering, including actual update lifecycles. Avoid assuming dense coefficient tensors or future optimization will satisfy the runtime target.

Questions 1–3 are a coupled interface problem, not a mandate for three independent batches. A later owner-approved bounded experiment may combine them with predeclared physical/learned gates and modular ablations. Question 4 may become binding earlier if the physical stress cases fail. No successor batch number, parameter sweep, training budget, threshold or schedule is frozen by this document.

### 4.1. Candidate: patch-wide SH ports + functional response tables (owner direction, 2026-12-10)

**Disposition: evaluation candidate only.** The owner requested retaining this option for future verification, not adopting it or starting a new batch.

Separate three architectural layers:

- **Geometry addressing:** retain the native parent patches, 64 equal-solid-angle bins, eight rays per bin, relation discovery and visibility semantics. The bins are sampling/address domains, not a mandatory basis for the transported field.
- **Transport ports:** represent each patch's incoming and outgoing directional field using a patch-wide spherical harmonic (SH) expansion, independent of bin boundaries. Evaluate at the actual ray direction rather than reading a scalar bin mean. A spatial basis times SH is the joint spatial-angular extension; angular-only SH is an isolation control, not a solution to within-patch spatial loss.
- **Intrinsic response:** permit bounded functional blocks or another suitable parameterization of the sender/receiver response kernel acting on these ports. The legacy rank-16 M = A C^T (64 x 64 logical response, per channel) is a baseline, **not an invariant**. Replacing the local factorization is admissible as a candidate if it improves physical response and learned reuse. This does not authorize changing native Q/P global-tail ownership or silently changing the common global comparison.

For example, define Psi_j(z) as a patch-wide angular basis Y_lm(omega), or a joint basis phi_k(x) Y_lm(omega). Use compatible source, outgoing and incident coefficient spaces, not necessarily identical ones:

    s(z) = Psi_i(z)^T alpha
    Bq(z) = Psi_o(z)^T b
    b = T_S alpha
    e = C_F(G) b
    B_single(z) = R_F(z) e

A ray-based transfer can evaluate the outgoing field at its actual sender endpoint and accumulate receiver moments:

    m_r = sum_q w_q Psi_r(z_rq) [Psi_o(z_sq)^T b_sq]
    e_r = G_r^(-1) m_r    (if expansion coefficients require a Gram solve)

Here G_r is the Gram operator for the chosen receiver measure, not the scene geometry G; alternatively use dual/orthonormal bases or keep moments with a compatible downstream operator. The weights must match the incident radiometric quantity, sampling PDF and integration measure. Full-sphere SH is orthogonal on the sphere, not automatically on a front hemisphere or cosine-weighted domain. Define the domain/extension, basis conditioning, local frames, coordinate transforms and validity on edits explicitly. Do not infer a full-sphere dielectric interior path contract from use of SH.

Potential advantages: direction-continuous queries, cross-bin sharing of the 512 native samples per patch, source-linear fixed-basis composition, and independent angular state resolution. With maximum degree L, ordinary full-sphere SH uses (L+1)^2 coefficients per spatial mode/channel; L=7 has 64 coefficients, matching one native angular state in scalar count only. This does not imply equal fidelity, stable reconstruction, or equal operator/runtime cost. The finite relation support may still be rank- or coverage-limited.

Functional table design must allow input-dependent outgoing shape and peak motion rather than WL125B ring-shared gain only. A block function over physical coordinates or a structured coefficient-space operator is a candidate; SH coefficient indices are not themselves physical spatial/angular coordinates. Do not mandate interpolation between degree/order indices, B7, a particular SH degree, or dense storage. Preserve linearity in source for fixed geometry, physical radiance nonnegativity/passivity as applicable, and source/pose-independent learned rules. Signed SH coefficients are allowed; negative reconstructed radiance, ringing, and narrow-lobe smearing must be measured rather than hidden by nonlinear clamping.

**Evidence required before adoption:**

- First isolate representation with identical physical reference fields, native pinned relation rays and independent reference halves: native scalar, patch-wide SH, spatial-only functional baseline where feasible, and spatial basis x SH. Include a bin-local functional candidate where useful to distinguish global versus local basis effects. Use both matched state-budget comparisons and fidelity/cost accounting; do not equate coefficient count with total memory.
- Separate outgoing reconstruction error, receiver projection and relation sampling/coverage. Evaluate held ray queries, sharp glossy and dielectric footprint stress tests, distributed controls and SSS contact regions. WL125B's 58.59% glossy and approximately 28.18% sphere stress-ray scalar-mean mismatch are motivating diagnostic references, not acceptance thresholds or final camera errors.
- If physical evidence qualifies, compare functional response tables with the native rank-16 baseline and compatible matched alternatives under declared training/data controls. Separate port changes from operator changes with modular comparisons; test actual source-dependent response changes and Event-3/HIGH camera quality, not only coefficient fit. Keep the common native global tail and LOW in these comparisons. Report geometry-edit parameter reuse and actual lifecycle costs.
- Account for SH evaluation/projection, Gram conditioning, persistent/temporary state, relation-coordinate/basis cache, operator cost and bandwidth. Do not assume precomputing dense patch-pair SH matrices is economical; ray-wise cached or fused evaluation remains an implementation option.

No candidate selection, specific numerical degree, new batch, relation-ray change, global-tail redesign or experimental threshold is approved by this addition.

### 4.2. WL126 physical evidence and open limits

- **Outgoing port.** WL126 kept the native parent patches, 64 equal-solid-angle addresses, eight relation rays per address and native visibility. A positive bin-local joint outgoing field qualified on held SSS and E2 physical sender queries. The 64-coefficient spatial × SH arm improved SSS and failed sharp ER fidelity. Increasing that SH arm to 324 coefficients still produced substantial negative radiance and lobe smearing. The qualified local port uses 28,224 coefficients per patch/channel and had substantial residuals on the independent optical footprints.
- **Native composition.** The tested one-flight pipeline evaluates the full outgoing field at the sender endpoint and projects cosine-weighted receiver endpoint moments through an explicit Gram. Dense diagnostic rays preserve the advantage for the measured Lambertian action. The original native table fails the qualified N5 and E2 T1 stress cases even with exact physical outgoing. The frozen ray table both omits contributing receiver/bin/sender keys and misintegrates flux on sampled keys. N7 passes. E2 T0 remains reference-limited. Native support adequacy is unresolved outside these cohorts.
- **Incident projection and learning.** The tested compact expansion preserves four projected diffuse actions while losing pointwise incident structure, including negative reconstruction even under dense physical input. The actual learned sender/receiver, need to replace rank-16, camera HIGH, geometry-edit reuse and lifecycle cost remain open. WL126 stopped at its physical gate. The native ECRO contracts remain the development baseline.
- **Deferred internal optical-domain compatibility.** An intrinsic optical-domain response may connect separate incident and outgoing boundary patches within the same optical domain. The external ports address those patches independently and editable external coupling continues to own only free-space flight. WL126 adds no internal dielectric mechanism or authorization.

## 5. Decision evidence

A credible closure distinguishes synthetic semantics, physical oracle action/delivery, learned held response, actual camera fidelity, edit reuse and engineering feasibility. Use original held SSS/contact and glossy E2 controls where compatible; report Event-3, unchanged global tail, HIGH-only and complete LOW+HIGH separately. Include sharp optical component controls and a distributed control, and report reference uncertainty. Analyze named artifact ROIs with provenance; do not equate LR3's painted-contact proxy with an owner-identified pillar. Preserve all historical comparison arms and use matched supervision, split, schedule and seed controls when attributing architecture effects. Real-scene and geometry-edit claims require actual corresponding evidence.

Stop or return to the owner when the native support cannot deliver the required field, a representation cannot express physical response, controls cannot be qualified, costs make the hypothesis impractical, or a different ownership/representation class is required. A valid negative result is closure for the tested mechanism. Do not rescue it by post-hoc thresholds or unapproved downstream work. Adoption requires an explicit owner decision and, if needed, a versioned successor contract.

## 6. Evidence references

- [WL122: Continuous local transport operator](../worklogs/122_WORKLOG_CONTINUOUS_LOCAL_TRANSPORT_OPERATOR.md)
- [WL123: Source information preservation](../worklogs/123_WORKLOG_ECRO_SOURCE_INFORMATION_PRESERVATION.md)
- [WL123A: Output information preservation](../worklogs/123A_WORKLOG_ECRO_OUTPUT_INFORMATION_PRESERVATION.md)
- [WL123B: Continuous sender reconstruction](../worklogs/123B_WORKLOG_CONTINUOUS_SENDER_RECONSTRUCTION.md)
- [WL124: Functional spatial refinement](../worklogs/124_WORKLOG_FUNCTIONAL_SPATIAL_REFINEMENT.md)
- [WL125: Implicit boundary functional transport](../worklogs/125_WORKLOG_IMPLICIT_BOUNDARY_FUNCTIONAL_TRANSPORT.md)
- [WL125A: Resolution-preserving functional transport compression](../worklogs/125A_WORKLOG_RESOLUTION_PRESERVING_FUNCTIONAL_TRANSPORT_COMPRESSION.md)
- [WL125B: Resolution-preserving functional source encoding and modular ablation](../worklogs/125B_WORKLOG_RESOLUTION_PRESERVING_FUNCTIONAL_SOURCE_ENCODING.md)
- [WL125B reviewer package](../../evaluation/125B/index.pdf) and [modular ablation](../../evaluation/125B/ablation/index.pdf)
- [WL126: Decoupled Functional Transport](../worklogs/126_WORKLOG_DECOUPLED_FUNCTIONAL_TRANSPORT.md) and [reviewer package](../../evaluation/126/index.pdf)

Original H2 intent is restored from the owner-supplied pre-batch design diagram and session handoff, cross-checked against the above Worklogs. This is a living design question, not a new experimental result or a repository-wide implementation audit.
