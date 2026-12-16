# H2 — Resolution-preserving Functional Transport: architecture contract and open questions

**Current as of:** 2026-12-11 KST (WL126 physical port and composition evidence).

**Status:** open research hypothesis within ECRO; not an adopted representation. WL126B added a qualified dense-control witness and stopped at compact incident-state insufficiency; it did not authorize a successor representation or implementation track.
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
- **WL126B dense-control closeout.** The historical dense functional flight retains a diffuse action advantage over scalar/native transport, while native functional composition remains dominated by missing relation support. The compact 16-D receiver is not sufficient for directional pointwise incident reconstruction.
- **WL126B richer incident candidate.** The owner-authorized 4×4 spatial × degree-3 real-SH candidate was tested against scalar64 and incident16 under independent dense halves. It improved N5/N7 stress reconstruction but regressed E2 T0/T1 and failed the required synthetic directional and all-fixture real gates; its negative reconstruction fraction also increased. Candidate not adopted. Stage C/D/E remain ineligible, and no successor representation is authorized.
- **WL126C local incident closure.** The bin-local `A4_local441` incident candidate passed synthetic and real N5/N7/E2 dense-coupling field/action gates. It reduced stress field L1 versus incident256 and reproduced the direct narrow-lobe action more accurately. The matched learned sender/receiver trial failed two seeds against scalar64/rank16/rank256 controls, so Stage C stopped and Stage D/E were not run. The local representation is not adopted, and no later candidate or relation redesign is authorized.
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
- [WL126B: Conditional H2 Closure under Qualified Geometry Coupling](../worklogs/126B_WORKLOG_QUALIFIED_H2_FUNCTIONAL_TRANSPORT.md)

Original H2 intent is restored from the owner-supplied pre-batch design diagram and session handoff, cross-checked against the above Worklogs. This is a living design question, not a new experimental result or a repository-wide implementation audit.

## 7. WL126D: implementation audit, learned recovery and rendered evidence (2026-12-13 KST)

Appended by WL126D; the sections above are unchanged. Full evidence: [WL126D Worklog](../worklogs/126D_WORKLOG_H2_IMPLEMENTATION_AUDIT_AND_LEARNED_OPERATOR_RECOVERY.md) and [reviewer package](../../evaluation/126D/index.pdf).

**Audit of WL126B / WL126C (verified).**
- The WL126C Stage C learned trial did not implement the H2 chain:
  - the "functional" sender received the scalar bin means;
  - the source family removed the scalar information;
  - there was no geometry coupling, and the receiver was non-linear;
  - the rank controls were unconstrained.
- Its STOP is kept as a record of an unqualified workload. It is not evidence about the learned operator.
- Stage B' reproduced exactly. Its receiver-action PASS was not precision-qualified at 128 rays per address, and its
  projection was non-linear.

**Re-qualified physical contract (WL126D Stage B'').**
- The linear bin-local `A4_local441` incident projection (P4L), with independent halves, reproduces directional
  receiver actions within 0.018–0.122 on N5 / N7 / E2_T0 / E2_T1. Scalar64 gives 0.13–2.0; the SH arms give 0.3–419,
  with negative reconstruction.
- It does not reproduce the pointwise incident field (L1 0.66–1.20).

**Qualified learned workload (C0) and learned chain (C1).**
- C0: exact native-scalar equality within groups, with a within-bin direction-only range of 0.84–1.14 against a
  scalar floor of 0.49–0.62.
- C1, the learned chain alpha → linear non-negative learned sender → dense geometry coupling + P4L → learned receiver:
  - on BEAM, 2.9–3.3 × below the scalar floor with both seeds;
  - non-inferior and better on the LIGHT, SSS_N5 and SSS_N7 families;
  - SYNTH training collapsed in both arms (disclosed).

**Rendered evidence (Stages D and E).**
- The learned chain replaces the native single-flight cohort component inside the actual ECRO HIGH readout, with LOW,
  native rest, native tail and camera paths shared.
- On 5 / 5 views (E2 glossy room with two lights, N5 two views, N7) and both seeds, the functional component is
  1.9–10.7 × closer to the physical oracle than the learned scalar chain. Native ECRO's cohort flight is 0.44–0.85.
- After a box edit, with frozen weights and only the geometry-dependent state rebuilt, the moved receivers keep their
  error level (0.06–0.07). Stale reuse gives 0.66–0.77.
- With the native eight relation rays instead of dense coupling, most of the advantage is lost.
- The learned component is 0.02–0.13 % of HIGH, so the complete frame cannot separate the arms at this coverage.

**Scoped verdict.**
- CONDITIONALLY SUPPORTED at component level under dense coupling: the actual learned H2 chain preserves within-bin
  transport information beyond native scalar ECRO through composition, rendering and a frozen-weight edit.
- Frame-level HIGH effect, full versus rank-constrained operator, and intrinsic cost are INCONCLUSIVE. The cohort-scope
  intrinsic chain takes about 17 ms (contended), 15–18 × the native whole-scene evaluation.

**Remaining uncertainties.**
- Frame-level effect where the learned component is a resolvable share of HIGH.
- Transfer to receivers outside the trained cohort: the sender's action loss used the evaluated receivers.
- Non-Lambertian receivers in the readout.
- Rank arms with more than one seed.
- Cause of the SYNTH collapse.
- Stationary receivers and sender-moving edits.
- Uncontended whole-scene cost.

**Geometry-coupling dependency (deferred track).** The measured advantage requires dense coupling. Whether a
production relation can deliver it belongs to the separate geometry-coupling track, which WL126D neither implements
nor authorises. H2 is not adopted, and no successor is authorised.

## 8. WL128: internal optical transport and H2 (2026-12-13 KST; in progress)

**Owner-approved development priority (2026-12-13):** internal optical transport precedes general H2
representation/runtime optimisation.

- WL128 (`docs/worklogs/128_WORKLOG_OBJECT_LOCAL_BOUNDARY_TO_BOUNDARY_FUNCTIONAL_OPTICAL_TRANSPORT.md`) tests an
  object-local optical domain with a learned boundary-to-boundary branch response, and its compatibility with the H2
  source state (the WL125B 7 × 3 encoding) and the WL126 local441 outgoing state. The candidate contract is
  [Internal optical transport](INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md).
- The deferred item of §4 ("internal optical-domain compatibility") is the question WL128 measures. Until WL128
  reports, nothing in this document changes, and no H2 representation, runtime or coupling decision follows from it.
- Tracks kept distinct: H2 functional transport viability; internal optical transport; production external geometry
  coupling; mesh-space partitioning; scene-wide H2 transfer and coverage; representation/runtime economics; denoiser
  requalification and final reconstruction.

**WL128 result (2026-12-13 KST; frozen `opt128_v1`).** Central verdict NOT_SUPPORTED.
- **V6 H2 compatibility: NOT_SUPPORTED.**
  - The learned excess over the same-interface physical capacity is within 0.10 on every G_C fixture.
  - The H2 7 × 3 source state (B0a) is inadequate on every fixture: bias_3.125 0.15–0.87.
  - The 7 × 7 source state is adequate only on the slab.
- **V7 ordinary vs correspondence: CONDITIONALLY_SUPPORTED.** Correspondence-aware is lower in 48 / 60 comparisons.
- The deferred "internal optical-domain compatibility" item is therefore measured as **not satisfied by the 7 × 3
  source interface** on these fixtures.
- Nothing in §1–§7 changes, and no H2 decision follows. Details:
  [WL128 worklog](../worklogs/128_WORKLOG_OBJECT_LOCAL_BOUNDARY_TO_BOUNDARY_FUNCTIONAL_OPTICAL_TRANSPORT.md).

## 9. WL130: medium-aware composable H2 (2026-12-14 KST; in progress)

Appended by WL130. The sections above are unchanged. Full record:
[WL130 worklog](../worklogs/130_WORKLOG_MEDIUM_AWARE_COMPOSABLE_H2_TRANSPORT.md).

**Owner-approved design direction (2026-12-14), recorded as given:**

> "Extend the existing H2–ECRO functional response and geometry coupling to support internal optical transport. Do not
> select an independent object-level optical MLP as the primary development architecture."

This is a direction for development. It is not an adoption.

**Unified hypothesis.** One H2 transport chain carries both exterior and interior propagation:

source → boundary response → outgoing → coupling → incident

**Candidate under test.** Nothing here is adopted.
- **State.** The medium-aware state is z = (boundary, side, medium, x, ω). Its representation depends on the response
  type of the boundary:
  - Opaque ports keep H2 moments.
  - Dielectric (singular-response) ports carry the concentrated atom state for every incident field.
  - The gather coupling converts opaque moments into dielectric incident atoms.
- **Boundary response.** One interface, `interact(d, n_out, inside)`, serves physical, learned, prior and opaque (WL126D
  sender) responses.
- **Internal coupling.** A geometry-only convex chord with Beer attenuation.

**Development evidence that shaped the state rule** (labelled development, not primary evidence):
- Moment source states lose concentrated optical information. For SRC 7×3 → OUT 3×7 the loss is bias_3.125 0.21–1.10
  across the four fixtures, and it grows with order.
- Projecting a distributed gathered field onto SRC moments also costs about 0.05 on PRISM, because a smooth dielectric maps
  incident angle onto receiver position.

**Measurement status.** Primary results follow in this section after the frozen run.

**Result (2026-12-14 KST; protocol `mch130_v1` + Amendment 1; batch closed).** Central verdict **SUPPORTED**. V1–V12 are
SUPPORTED. V13 is CONDITIONALLY_SUPPORTED, because learned composition takes 5.4–10.7× the physical time.

The scope is four convex homogeneous fixtures and two interface materials.

- **State.** With PhysK, the selected state (B4) equals the oracle on every light, beam and TIR configuration
  (≤ 1e-9).
  - It separates the beam pair exactly.
  - The existing H2 7 × 3 moments separate 0.18–0.35; fine moments separate 0.56–0.70.
  - With BOUNCE, the opaque scalar cell state adds ≤ 0.012 bias_3.125.
- **Learned interface response (C2).** One network per material, about 10 k parameters, two seeds.
  - It reproduces the physical composition: bias_3.125 ≤ 3e-4 on smooth fixtures, 0.024–0.029 on the rough sphere.
  - Every per-order group passes, through 64 orders, including prism TIR.
  - It is lower than WL128 C3 (570–590 k parameters) on every fixture.
- **Rendering and edits.** Actual ECRO rendering recovers the oracle improvement (R 0.999–1.005). Frozen-weight rigid
  edits are reused (R 0.999–1.001; stale changed-region error 0.55–2.57).
- **Contract fact.** For smooth interfaces the learned part is the energy split only. Directions and the TIR condition
  come from the analytic kinematic prior.
- **Opaque scope.** Optical scenes used the scalar H2 room-cell state. The WL126D opaque regression group was reproduced
  separately.

Nothing is adopted. No successor is authorised.

## 10. WL130A: camera-visible optical appearance and RGB (2026-12-14 KST; completed)

**Classification.** WL130A is a suffix batch of WL130. It extends the WL130 mechanism (medium-aware state, interface
response, chord coupling, repeated composition) to the camera side and to RGB evaluation. No new learned mechanism is
introduced, and the WL130 checkpoints are used frozen.

**Owner-approved priorities (2026-12-14, recorded as given).**
1. Complete camera-visible optical appearance and RGB validation before BMW27 Glass.
2. Continue quality development alongside gradual representation and execution-cost reduction.

**Stage A finding (code audit, before any fix).** The WL130 frame `N + OPT1 + OPT2 (+ BOUNCE)` contains:
- no directly visible emitter (pt86 `N` has no emission at hits; `OPT` skips emitter hits);
- no camera-visible transmission, refraction or internal reflection (`N` ends at transmissions; `OPT` skips
  camera rays whose first hit is the domain).

Evidence and the batch narrative: `docs/worklogs/130A_WORKLOG_CAMERA_VISIBLE_OPTICAL_APPEARANCE_AND_RGB_TRANSPORT.md`.
This section records priorities and a scope; it is not an adoption or a successor authorisation.

**Result (2026-12-14, protocol `cam130a_v1`, freeze `d350c4fe`; central PARTIALLY_SUPPORTED).**

Supported by the predeclared rules:
- Corrected camera readout: every camera sample is owned by its first hit (room, emitter or optical domain).
- The directly visible emitter is exact (bias 0.0000–0.0001). The original WL130 frame left it black.
- The camera-visible dielectric changes from OBJ energy ratio 0.06–0.21 (original frame) to 0.983–1.007 per channel
  with the learned response (bias <= 0.016).
- Reflection, transmission and internal reflection on smooth interfaces match the tagged reference (0.97–1.00).
- Per-channel absorption is recovered against chord length within 2 %.
- Colour, two-light, move and absorption edits are reused with frozen weights.
- Pure-room pixels equal the WL130 frame exactly.
- Smooth camera chain: sharing it across arms is exact and 2.1x faster.

Not supported:
- V6: the refracted-background correspondence on the slab and prism second view is 0.918 / 0.946 (rule 0.95). The
  physical arm gives the same values.
- V8: the C1 CAUSTIC chromaticity is 0.030 vs floor 0.011 in every arm, the original WL130 frame included. That region
  is the unchanged room-first receiver readout.

Conditionally supported:
- V5: the rough learned internal-reflection component is 0.82–0.86 of the reference (physical 0.98–1.00).
- V15: the rough learned camera side costs 3.95x the physical one.

On smooth interfaces the learned camera excursion equals the physical one to <= 1e-4 (OBJ bias). Nothing is adopted.
No successor is authorised.

## 11. Qualified execution reuse on the WL126D E2 cohort

Constructing the intrinsic operator is separable from applying it. A runtime may keep the frozen sender kernel for a
matching checkpoint, current spatial feature buffer and angular basis. The current coupling backend and illumination
enter after kernel construction. The receiver has its own dependency on the node features and mass of the receiver
contract. Albedo is applied at each evaluation. Device, dtype, evaluation mode and numerical policy are part of the
operator's validity.

Geometry updates rebuild the coupling and projection from the current geometry. They may reuse the frozen parameter
instances and any bitwise-preserved intrinsic input buffers. A demand-limited contraction can derive a temporary
address set from that current coupling and keep the complete operator available for other consumers. A changed
coupling needs a fresh plan or a proof of identical support. The E2 native-bank result applies to its existing
relation coverage.

These are experiment-local lifecycle contracts. Operator sharing and cache residency still require scene-level
qualification. [WL133A worklog](../worklogs/133A_WORKLOG_FIDELITY_PRESERVING_EXECUTION_OPTIMIZATION.md).
