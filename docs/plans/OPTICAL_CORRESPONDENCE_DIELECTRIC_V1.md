# Optical Correspondence Query Representation for Smooth Dielectrics (OCQ v1) — WL120 candidate design

**Status:** unadopted candidate design for WL120 (branch `ecro_dielectric`). The owner's brief was titled "WL110"; the owner renamed
the batch to WL120 on 2026-12-06. Existence of this plan is not adoption, not ECRO integration and not a change of the LOW/HIGH
contract. The frozen numerical rules live in `experiments/ecro_oc120/protocol/oc120.json`; where this text and the frozen protocol
differ, the protocol governs.

## 1. Starting evidence (authenticated against the WL119B package, freeze 476b8e04)

| Brief statement | WL119B value and estimand | Use in WL120 |
|---|---|---|
| EXC bin error ≈ 0.524 | 0.5243 [0.5165, 0.5319]: WL119A EXC on s16 r0 with Ω_frame vs F1_exact, debiased bin-level relative RMS, 160 C2 lights, sphere | context only |
| Cell-uniform chain predictor ≈ 0.446 | 0.4455 [0.4393, 0.4520]: W_s measure, s_conv, same norm | X role (input-side estimand) |
| Ridge decoder 0.0269 / 0.0239 | noise-corrected global linear map s_conv → F1_exact, held-out dictionary lights, point-light direct fields only | not a universal bound; not reused as a candidate |
| E1 transfer 0.394 | the sphere decoder applied to room-reflected Ebar_s inputs, target F2 (second event), 33 lights | context only |
| Nonlocal exit share 0.833 | median over C2 lights of the τ·L share exiting in another coarse cell | motivates a nonlocal (map) operator |
| Translation discrepancy 0.0010 / 0.0021 | ‖X_moved − X‖_F / ‖X‖_F of the coarse chain operator, CRN | object-local invariance precedent |
| Finest source encoding 0.075 / 0.1284 | spr_m16 input × coarse output, cell-uniform chain predictor (an excursion-operator quantity) | context only |
| Floor caustic 0.1465 at 524,288 states | Stage D e[SA_f8_m4] vs pt, S_VCS floor caustic, class-2 component of R1 HIGH only | the G baseline of the primary estimand |
| No candidate adequate on all gated ROIs | 0 / 8; H_OUT SUPPORTED (under support gate D1) | G baseline |
| H_FAC, H_OPT INCONCLUSIVE; learned NOT_ADMITTED | unchanged historical labels | unchanged; nothing here is a factorization test |

Two WL119B facts fix the design:
1. Under R1, LOW = camera events 1–2 and HIGH = events ≥ 3 read at the event-2 vertex x2. Light reaching x1 through the glass
   directly from the emitter (the direct caustic) is LOW. The class-2 HIGH (x2 on the dielectric outer surface) is therefore the
   dielectric's exit radiance due to light that had at least one external event before entering it (room-reflected incidence).
2. The WL119B Stage D candidates are probe estimates of cell / bin averages of the exact class-2 read v_pt, compared on the same
   camera reads with a debiased block metric (tol 0.05). The same machinery measures any new read representation on the same reads.

## 2. Formulation

Boundary phase-space state z = (x, ω, s): x on the dielectric boundary ∂D, ω a direction, s the side / medium state. For a smooth,
homogeneous, lossless dielectric (IOR η) with a convex boundary, the object-local operator from external incident radiance to
external exit radiance is a finite sum of weighted delta correspondences

    L_out(x, ω) = Σ_b τ_b(x, ω) · L_in(Φ_b(x, ω)),   b ∈ {R, T Rᵏ T : k ≥ 0},

where Φ_b maps the exit state to the pre-image external state (entry point and incoming direction) and τ_b is the product of
unpolarised Fresnel factors along the branch (F for reflections, 1 − F for transmissions, TIR → F = 1; the η² radiance factors of
entry and exit cancel for air → glass → air). Φ_b preserves projected étendue, so K_opt(z_o, z_i) = Σ_b τ_b(z_o) δ(z_i − Φ_b(z_o)).

Separation of information:
- **Material-local interface response** (Snell, Fresnel, TIR at one interface): explicit, analytic. Never tabulated.
- **Object-local optical transport** (Φ_b, τ_b: the composition of interface responses along internal chords): depends only on the
  object's shape and IOR; source-independent, scene-independent, invariant under rigid motion in the object frame. Represented either
  exactly (traversal of the object's own geometry) or by a compressed object-frame map.
- **External scene-dependent radiance and coupling** (L_in at the pre-image states; where exit light lands): owned by the external
  representation. Under ECRO this is LOW (events 1–2, explicit) and the HIGH tables of opaque surfaces (learned in deployment;
  physical oracle tables here).

Rough dielectrics replace each delta interface response by a microfacet lobe: K_opt becomes a kernel spread around the specular
correspondence (more internal events, a direction distribution per entry state). A deterministic map is not a valid response contract
there; rough coverage is outside OCQ v1 (NOT_RUN), described only from existing WL119B chain statistics.

## 3. Principal hypothesis and candidate

**H_OC.** For a smooth dielectric object, the dielectric's own outgoing-radiance tables (cell × bin) and the cell-uniform excursion
operator can be replaced by an object-local optical correspondence through which every dielectric-surface HIGH read is routed to the
external representation at its pre-image states. Because the dielectric's boundary radiance is fully determined by (external field ∘
correspondence), representing it separately is redundant and lossy; routing preserves the coupled spatial–directional structure
without tabulating it. The remaining class-2 error is then the external representation's error at the pre-image states.

**Candidate OCQ (optical-correspondence query representation).**
- *Persistent object-local state:* the object's geometry and IOR in its own frame (exact variant OCQ-x: in-scene traversal of the
  object's own surface, i.e. the geometry already present for LOW tracing), or a compressed object-frame correspondence map
  (OCQ-m0: per-slot pre-image rays and throughputs of the transmission branches at the slot centre; OCQ-m1: the same plus the
  first-order Jacobian of the pre-image ray with respect to the four slot coordinates), on the WL119B slot layouts
  (cells × ECRO bins × sub-bins). The external-reflection branch is computed analytically at the query point (material-local).
- *Class-2 read (HIGH at an R1 event-2 vertex on the dielectric outer surface):* enumerate the branches at (x2, ω = x2 → x1), choose
  one branch per probe sample with probability τ_b / Σ τ (weight Σ τ), cast its pre-image external ray, and evaluate the external
  field at the first external hit r: zero if r is the emitter (that path is LOW), otherwise r's total outgoing radiance toward the
  object (direct + higher order), taken from the external representation.
- *External field contracts:* E-exact (point evaluation at r, oracle / diagnostic), E-ℓ (the cell average over r's room cell at
  level ℓ: 25 cm = the existing ECRO layout, 12.5 cm, 6.25 cm, 3.125 cm; this is what an idealised room table at that layout returns:
  the information limit of the layout, not the error of a built or learned ECRO field), and two attribution diagnostics: E-d (exact
  direct at r + cell-averaged rest) and E-dd (exact direct + exact dielectric-direct at r + cell-averaged rest). The diagnostics evaluate
  part of the external field explicitly and cannot establish input sufficiency. The 3.125 cm level was added before the freeze, after
  development values showed that the ceiling reads see the floor caustic through the sphere: it measures where the resolution
  requirement relocates; it is not a rescue (a refined level gives at most CONDITIONAL sufficiency, and its storage in the ECRO slot form,
  6.6 MB at 6.25 cm and 27.9 MB at 3.125 cm, exceeds the H_EFF storage bound).
- *Input interface to a learned external operator:* the dielectric's first-event contribution to the operator's E1 input (the
  incident field at room patches from light that left the emitter and made exactly one dielectric excursion) is computed by a light-side
  push through the exact correspondence (Cpush: pairs of emitter and object-surface points, the entry state's exit rays by reciprocity,
  deposited per room patch and incident bin), instead of reading a binned glass sender (EXC / X / F1) through the operator's state rays.
  The declared deployable budget is 2^18 light-object pairs per light (Cpush_D, about the 294,912 rays of ECRO's room state-ray set),
  scored as one realisation; 2^22 pairs are reported as the push's bias level. Pre-freeze development change: the receiver-side
  alternative (routing the operator's own 8 state rays per bin through the correspondence, C8) was measured in development and cannot
  carry the focused first-event field with that quadrature (bin-level error 1.04–1.09 against a dense reference, on a ray set that was
  not ECRO's own; the frozen run uses ECRO's own state rays); C8 is kept as a descriptive arm.
- *Lens geometry note:* the WL119B lens PLY carries no normals, so Mitsuba computes vertex normals (smooth shading; the WL119B lens_b
  docstring's "flat-shaded" is inaccurate: shading vs facet normal mean 0.12°, max 0.46° on LZ). The correspondence, the exact reads
  and the path references all use the same shading frames.

What OCQ is not: it is not a renamed EXC or a finer table (no dielectric boundary field is binned, on either side); it does not change
LOW (R1 counting, Q's LOW estimator unchanged); it never uses the emitter inside a HIGH read (pre-image emitter hits are LOW); it never
traces external higher-order transport (one geometric external ray per sampled branch; all external radiance comes from the external
representation); it introduces no fitting or learning.

**Difference from WL119B's mechanisms.** EXC and the chain predictor X bin both the incident field (input slots) and the exit field
(output slots) and connect them by a matrix; G bins the exit field. OCQ bins neither: the read state is mapped pointwise to its
pre-image and the external field is read there.

**Ownership.** R1 is the primary contract and is unchanged; every class-2 read is still HIGH. A different event semantics (an
excursion that is not an event, Rdt) is not used by OCQ. The class-1 "dielectric-direct at x2" evaluation (D-dd) changes which part of
HIGH is explicit and is reported only as a diagnostic.

## 4. Roles, arms and input contracts

| Role | Arm | What it is |
|---|---|---|
| P | path reference | Mitsuba `path`, as qualified in WL119A/B; new for new fixture-views |
| exact read | pt120 (and WL119B pt) | exact point, exact direction, Fresnel-sampled continuation through the object (the class-2 reference h) |
| G | SA_<layout> | WL119B probe estimate of the glass-surface table at (level, m): coarse_m1 … f8_m4, spr_m16 |
| X | EXC / X(s_conv) / F1_exact senders | input-side estimand only (Stage C) |
| O | OCQ-x × E-exact | exact correspondence with exact external access (correctness and decomposition control) |
| C | OCQ-x × E-ℓ, OCQ-m1/m0 × E-exact, OCQ-m1 × E-ℓ | the candidate at its own constructible input (E-ℓ) and its compressed forms |

Common input contract for the mechanism comparison (H_MAP): G's table entries are physical averages built with exact external
transport; OCQ-m0/m1 × E-exact also use exact external information. Both therefore receive exact external information; they differ
only in what is stored (radiance per slot vs. correspondence per slot). The practical comparison uses OCQ with E-ℓ, i.e. the external
field at a table layout, against G at its own layouts (both are oracle-table quality here; a learned operator would add its own error
to either).

## 5. Estimands

1. **E_D (primary, scene level):** the WL119B Stage D class-2 read error e[X] = √(max(Σ_b w(x₁ − h₁)(x₂ − h₂), 0) / Σ_b w h₁ h₂)
   over full 8 × 8 blocks of a ROI, two camera seeds as replicas, h = the exact read on the same reads (pt120 for OCQ arms, WL119B pt
   for G arms; pt120 and the OCQ arms use independent random streams), launch-jackknife SE. Gated ROIs: S_V0 receiver − caustic, S_VCS
   floor caustic, S_VCC ceiling (WL119B gates and support rules). Three-state rule at tol 0.05: ADEQUATE iff ε ≤ 0.05 and SE ≤ 0.015;
   INADEQUATE iff ε − 2 SE > 0.05; otherwise PRECISION_LIMITED; a non-finite ε (a ROI without signal) is NOT_EVALUABLE. Materiality: a
   ROI enters a class-2 decision only if its class-2 share of the camera's R1 HIGH is ≥ 0.01 (WL119B's rule). Contracts (O vs pt120, the
   exact reads vs the camera's own class-2 / class-1 HIGH on the same reads, Q vs P on the new fixture-view): |signed_sq| ≤
   max(z SE, 1e-4) and |energy − 1| ≤ 0.005 + z SE with a familywise Bonferroni z over the tests of each family (z = 2.73 for 8 tests).
2. **E_E1 (input interface, object level):** per held-out C2 light (128–159; development runs use 96–127), the room-patch ×
   incident-bin first-event incident field through the dielectric (one excursion, emitter directly behind): Cpush_D (candidate, 2^18
   pairs per light, one realisation), Cpush at 2^22 pairs, C8 (gather on ECRO's own state rays), the ECRO binned senders (F1_exact, X,
   EXC) read through the state rays, an opaque-sender control, against a dense receiver-side gather (1,024 rays per bin, two sets).
   One-realisation arms are scored with their sampling noise; paired differences resample the lights jointly.
3. **E_cam (complete transport, descriptive):** the camera estimator with the class-2 HIGH of each arm substituted: per row the arm's
   class-2 error relative to the complete camera image (eps_cam), and matched-exposure renders with shared-scale residual maps.
4. **Costs:** per-read query wall time on four bench views (the three gated sphere views and the lens focal view; GPU exclusivity
   recorded), rays per read and per camera sample, persistent storage (refined room fields in the ECRO slot form), map construction
   (measured alone), oracle glass-table and refined room-field construction (labelled estimates from rates measured at production width),
   the E1 push per light (measured alone), and the per-arm launch-variance ratio (sampling-variance cost at equal sample budget).

## 6. Stages

- **A — formulation and freeze.** This plan, the protocol, the contract tests, development runs on non-primary seeds only.
- **B — isolated correctness.** Branch enumeration vs. Mitsuba's dielectric BSDF; Snell / Fresnel / TIR; energy; index-matched
  identity; reciprocity; rigid-transform invariance; zero input and superposition; repeated entry; float precision; map build.
- **C — information sufficiency and composition.** E_D decomposition (correspondence approximation: OCQ-m vs OCQ-x; external field:
  E-ℓ ladder vs E-exact; their interaction: OCQ-m1 × E-ℓ; attribution diagnostics E-d, E-dd), E_E1 (input interface), and the
  through-lens class-1 relocation diagnostic D-dd.
- **D — scene validation.** Sphere S (V0, VCS, VCC), S105, M (null), O (control), slab L, lens LZ (V0, VCL, VTL), LZ_P (VTL, F4c),
  LZ_M; renders and residual maps; per ROI the camera's TIR and F4c shares and the TIR-branch share of the class-2 read.
- **E — reuse and cost.** Held-out lights 128 / 129 (V0, ZC); rigid translation (S_moved, LZ_moved) and rotation (LZ_rot, new) with
  the canonical-pose map reused; external geometry changed with the object fixed (LZ_P V0, descriptive); cost measurements and the
  cost decomposition (reused parameters, reused object-local state, recomputed input, recomputed external transport, per-query work).

## 7. Decision rules (summary; frozen in the protocol)

- **Stage B gate (semantics):** all contract tests pass (one candidate: a failure on any fixture stops it) and O (vs pt120), pt120 (vs
  WL119B pt) and pt120 (vs the camera's own class-2 HIGH) satisfy the correctness contract on every gated ROI; otherwise STOP_B and
  every hypothesis label is NOT EVALUABLE.
- **Optical representation adequacy:** the Stage B gate, O's contract on every material ROI of every view with launch-jackknife
  support and a qualified reference (familywise z; ROIs below the support are listed, descriptive), and H_MAP: SUPPORTED iff H_MAP is
  SUPPORTED; CONDITIONAL iff H_MAP is measured CONDITIONAL / NOT SUPPORTED and the exact correspondence is ADEQUATE on every gated ROI
  (only exact traversal is adequate); INCONCLUSIVE otherwise; NOT EVALUABLE if the gate failed only on a reference contract.
- **H_MAP:** compressed correspondence vs. radiance grid under the common exact-external input, object-local storage only: SUPPORTED
  iff a map within the largest tested grid's storage is ADEQUATE on every gated ROI below the storage of any adequate grid and beats
  every larger non-adequate grid on the floor caustic (paired CI); NOT SUPPORTED only if every such map is dominated by a grid of equal
  or smaller storage; a frontier crossing is INCONCLUSIVE; precedence SUPPORTED > CONDITIONAL > NOT SUPPORTED. **H_MAP_practical
  (brief Q3):** the decisive map with the room field at a practical level stays ADEQUATE on every gated ROI within the storage bound.
- **Input-field sufficiency:** OCQ-x × E-25cm ADEQUATE on all gated ROIs → SUPPORTED; only with a refined level (12.5 / 6.25 /
  3.125 cm) → CONDITIONAL (relocated); no level adequate and each INADEQUATE somewhere → NOT SUPPORTED (STOP_INPUT).
- **Output-field sufficiency:** the weaker of input sufficiency (the dielectric surface's own output is produced by correspondence) and
  the through-lens receivers (class-1 reads on the two through-focal ROIs, class-1 reference qualified): SUPPORTED at 25 cm cells,
  CONDITIONAL with refined cells, NOT SUPPORTED if each refined level fails somewhere.
- **H_EFF:** a practical configuration (exact traversal or a map, with the room field at a level) ADEQUATE on every gated ROI, with
  extra persistent storage (the refined room field in the ECRO slot form + map bytes) ≤ the largest tested grid, below any adequate
  grid's storage, and added rays per camera sample ≤ 0.25 × the camera estimator's on every bench view → SUPPORTED; ray cost not
  measured → NOT EVALUABLE; adequacy beyond a cost bound, or practical dominance without adequacy → CONDITIONAL; otherwise NOT SUPPORTED.
  The blocker 'computational cost' is named only when an adequate configuration fails a cost bound.
- **H_REUSE:** reused vs rebuilt object-local state. State level: T7 (translation, rotation) and T11 (a map rebuilt at the moved pose
  equals the transformed canonical map); the map holds no source information by construction. Scene level: on the translated
  configurations (S_moved, LZ_moved) the canonical map used through the rigid transform is compared, on the same reads, with the same map
  rebuilt in that scene (paired CI upper bound ≤ 0.01 on every material ROI, at least one pair per translated object). Label
  preservation at held-out lights, rigid edits and the
  external-geometry change is reported descriptively: it also measures how the representation's adequacy depends on the configuration,
  which no reuse can remove (development chain 4 showed such changes, e.g. a lens map at the rotated pose, with T7 passing; the rule
  was changed from label preservation to this comparison after that development result — disclosed in the pre-freeze notes).
- **H_COMPOSE:** (a) structural: the read needs no external higher-order transport; (b) input sufficiency SUPPORTED / CONDITIONAL; (c)
  Cpush_D non-inferior to ECRO's own state-ray gather for opaque senders, + 0.02, by the paired CI upper bound, sphere and lens, patch
  and bin level.
- **Lens transfer (Q6):** over every material ROI of the lens room and focal views with launch-jackknife support (the room view's
  small annulus and near-floor ROIs fall below it and are listed): the practical arm at the sphere's level ADEQUATE (i) and a
  storage-matched lens-map advantage over the lens grids (ii): SUPPORTED (i)+(ii), CONDITIONAL (i) only.
- **Rough coverage:** NOT_RUN (contract excludes it). **Existing ECRO compatibility, learned integration:** NOT_RUN (Phase 2).
- **Phase 1 gate (answers brief question 12):** optical, H_MAP, H_MAP_practical, H_EFF, H_REUSE and H_COMPOSE SUPPORTED; input,
  output and lens SUPPORTED or CONDITIONAL (relocations and caveats named); blockers name the failing categories; a gate outcome, not
  an adoption.
- **Stops:** STOP_B (semantics; the chain stops), STOP_INPUT (no external level up to 3.125 cm adequate; the chain stops), STOP_MAP
  (the compressed maps stop as candidates: they leave H_EFF, the practical frontier and lens (ii), and H_REUSE becomes NOT RUN; the
  chain continues with exact traversal), STOP_ORACLE (no practical configuration adequate: any advantage needs the oracle field) and
  STOP_REUSE (the final H_REUSE NOT SUPPORTED) as final markers; STOP_EXPLICIT holds by construction (one external ray and a lookup per
  sampled branch) and is not a runtime test.
- **Execution:** the evidence run uses development-disjoint seeds at the frozen budget only (DEV 0 requires SCALE 1; OC120_DEV must be
  explicit); the runner schedules at most 6 processes under an estimated GPU-memory budget and times jobs out after 2 h; the code is
  re-verified against the protocol before every stage, the read-only inputs against the protocol's hashes.

## 8. Known risks

- The external field at magnified or focused pre-images (bright ceiling near the emitter, floor caustics seen through the sphere) may
  need finer than 25 cm cells: the resolution requirement may be relocated, not removed. E-ℓ and the diagnostics measure this.
- Through-lens class-1 reads (F4c) are untouched by OCQ; their 25 cm floor-table failure (WL119B 0.434) remains a receiver-side
  limitation; D-dd measures how much of it is dielectric-direct light.
- OCQ-m1 linearisation fails where branch topology changes inside a slot (silhouette, TIR onset, rim); the error is reported, not
  repaired.
- Per-read cost moves from a table lookup to traversal + one external ray per sampled branch, and one-branch reads add sampling
  variance (reported as the launch-variance ratio).
- ECRO's 8-ray receiver quadrature under-resolves focused first-event light regardless of the dielectric representation (development
  C8); the light-side push replaces it at a per-light construction cost that is measured, and its noise at the declared budget counts.
- A relocated resolution requirement (refined room cells) costs storage in the ECRO slot form and a refined-field construction; both
  are charged to H_EFF.

## 9. Pre-freeze review amendments (2026-12-06)

An adversarial review of the implementation, rules and protocol (five reviewers; every finding independently re-checked by a refuter;
no new measurement) confirmed 39 of 50 findings, refuted 9 and left 2 uncertain. Amendments made before the freeze: zero-signal ROIs
and multiplicity in the optical contract (materiality, familywise z); H_COMPOSE (c) rescored as a one-realisation, CI-based
non-inferiority at a declared push budget on ECRO's own state rays, sphere and lens; H_EFF required SUPPORTED in the Phase 1 gate, with
slot-form storage, the grid condition and four bench views; H_MAP not-supported only by dominance, STOP_MAP no longer stopping the
chain, and H_MAP_practical added; H_REUSE every-pair rule; lens decision ROIs mechanical with storage matching; reference contracts
(exact read vs Q, Q vs P on the new fixture-view, class-1 reference); costs (construction estimates, push cost, exclusivity, wall-time
labels); execution (seed regime recorded and checked, lock, signal trap, hash verification, E1 resume, CUDA-free analysis); development
exposure listed in the protocol and development E1 lights made disjoint. Two changes were reverted after their refutation (the
first-order map stencil keeps state-validity masking as declared in §8; the output rule keeps its per-level reading). A development
chain then showed that label preservation under rigid edits measures configuration-dependent adequacy rather than reuse; H_REUSE became
the reused-vs-rebuilt comparison (disclosed). A second review (four reviewers on the amended code; 32 findings) led to the lens ROI
support rule, the reference-qualified O scan, blocker attribution, the STOP_MAP consequences, unique per-view seed keys and further
execution safeguards; a development chain that exhausted the GPU memory led to the memory-budget scheduler. The pre-freeze notes and the
WL120 worklog list each finding and its disposition.
