# Internal Optical Transport — object-local boundary-to-boundary contract (WL128 candidate)

**Current as of:** 2026-12-13 KST (WL128 design and implementation, before primary evidence).

**Status:** experimental candidate contract for WL128. Nothing here is an adopted production architecture, a change of the
LOW/HIGH contract, or an authorisation of later work. The frozen numerical rules live in
`experiments/ecro_opt128/protocol/protocol128.json`; where this text and the frozen protocol differ, the protocol governs.
**Authority:** [Architecture](../Architecture.md) owns the adopted contracts; [document ownership](../README.md) governs
changes. Relation to H2: [H2 functional transport contract](H2_FUNCTIONAL_TRANSPORT_CONTRACT.md). Earlier dielectric
design: [OCQ v1 (WL120)](OPTICAL_CORRESPONDENCE_DIELECTRIC_V1.md), a historical candidate that this document does not replace.

**Owner-approved development priority (2026-12-13):** internal optical transport precedes general H2
representation/runtime optimisation.

## 1. Question

Can dielectric internal optical transport be represented as a physically credible, reusable, learned functional response?
This includes cross-boundary transmission and repeated internal reflection. The response must be compatible with H2, and
learned HIGH must not be replaced by explicit physical transport.

## 2. Optical domain

An optical domain D is one dielectric object with a convex boundary, defined in object-local coordinates by the
intersection of half-spaces (planes `n·x ≤ d`) and balls. Boundary faces are the constraints. The local normal is taken
at the hit point; there is no shared patch normal.

- **Media:** outside is air. Inside is glass with ior η and optional Beer absorption σ_a (RGB).
- **Interfaces:** smooth (unpolarised Fresnel, Snell, TIR) or rough. A rough interface is GGX α with VNDF sampling and a
  splitting estimator with weights F·G1 and (1 − F)·G1, in importance (light-tracing) transport.
  - The η² radiance factors of entry and exit cancel for air → glass → air.
  - The single-scatter masking loss 1 − F·G1 − (1 − F)·G1 is recorded as `masked`, matching Mitsuba's roughdielectric.
- **Placement:** a rigid transform x_w = R x_l + t. The domain definition (shape, η, σ_a, α) has an identity hash that
  does not depend on placement.
- **Fixtures (WL128):**
  - SLAB: the D01 slab.
  - PRISM: a right isosceles prism with tint and TIR.
  - SPH: the D01 sphere.
  - RSPH: the D01 rough sphere, α 0.10.

## 3. Boundary ports and functional states

Exterior and interior ports are addressed by (patch, angular bin).

- **Patches:** a fixed per-face partition. Sphere 8×4; slab ±x 3×1, top/bottom 4×3, ±z 4×1; prism legs and hypotenuse
  2×2, caps 1×1.
- **Bins:** 64 equal-solid-angle bins in the local frame at the point.
- **Bin-local functional states:** multilinear hat lattices over q = (u_p, v_p, zz, pp), with (n_xy, n_ang) =

  | State | Lattice |
  |---|---|
  | H2 source SRC | (7, 3), the WL125B encoding |
  | Refined source SRCF | (7, 7) |
  | Outgoing OUT | (3, 7), WL126 local441 |
  | Refined outgoing OUTF | (5, 11) |
  | Interior INT / INTF | (3, 7) / (5, 11) |

  Moments are hat-weighted flux. Decoding uses lumped-mass importance sampling.

## 4. Path families and the exact oracle

For an exterior incident ray at boundary point x with direction ω, the domain response is a finite sum of branches:

- b = 0: external reflection R.
- b = 1 + k: T Rᵏ T (k internal reflections).

The families are R, TT, TRT and TRkT (k ≥ 2), plus a TIR tag. The independent exact oracle traces up to k = 63. It keeps a
ledger of exit, trapped (remaining after 64 orders), absorbed (Beer) and masked (rough) flux, and closes energy to ≤ 1e-9.
It is checked against an independent Mitsuba 3.5.1 light tracer (Stage A).

**Event semantics (renderer-derived, not notation).**
- An internal propagation segment does not add a scattering event.
- Under the R0 convention every interface interaction is an event: an optical excursion followed by a Lambert receiver x1
  seen by the camera is R at event 2, and T Rᵏ T at event k + 3. A second receiver x2 adds 1.
- Under the R1 convention one excursion is one event: x1 is event 2 (LOW), x2 is event 3 (HIGH).
- Both labellings are reported. The physical paths are not collapsed.

## 5. Candidate mechanisms

| Arm | Mechanism | Role |
|---|---|---|
| B0 | exact oracle | physical reference |
| C0 | exact response truncated to KB = 24 transmitted branches, replaying B0's random stream (paired) | physical capacity of the learned branch response |
| B0a / B0af | exact response fed by the SRC / SRCF source state | H2 source-interface capacity |
| B2 / B2f | explicit two-sided composition: interior outgoing state on INT / INTF, exact object-local chord to the next boundary point, interface split, Neumann orders until the remainder < 1e-6 or 64 orders | explicit composition reference |
| B3 / B3f | exact exits projected onto the OUT / OUTF outgoing state | ordinary compiled response |
| B4 / B4f | exact branches stored at SRC / SRCF input-lattice nodes, multilinear interpolation over nodes sharing the nearest node's exit face, exits projected onto that face | correspondence-aware compiled table |
| C1 | scalar (patch, bin) → (patch, bin) table per family (uniform-radiance cells) | scalar optical response with internal paths |
| C4 / C4a | exact R + TT only | correspondence-only control without internal reflection |
| C3 | learned branch response | learned compiled response |
| C3a / C3af | C3 fed by the SRC / SRCF H2 source state | learned response through the H2 interface |
| C2a / C2af | as C3a / C3af, output projected onto OUT | ordinary learned functional response |
| C3h | exact TT + learned k ≥ 1 | hybrid diagnostic |

**Learned response C3 (object-local, source-independent).**
- An MLP (4×384, SiLU, 6-octave Fourier features of x / R_s, the transmitted direction and ω) maps an exterior incident
  state to KB transmitted branches. Each branch gives an exit point, an exit direction and an RGB throughput (sigmoid).
- For rough domains each branch also gives position and angular spreads, which are drawn as Gaussian footprints.
- External reflection is the analytic interface response.
- Exit points are snapped onto the boundary (selecting the exit face), and directions are forced outward.
- Training uses exact-physics branch targets on object-local inputs: area-uniform boundary points and cosine incident
  directions. No light and no scene are involved. The pool is refreshed during training.
- The response is linear in source flux by construction; the throughput is a per-input multiplier.
- The learned parameters are frozen after training and reused under rigid edits.

## 6. Ownership in rendering

- The native ECRO image N (tracer_d01, pt86 rules) contains no light → domain → receiver path: NEE through the domain is
  occluded, and a transmission ends the path.
- The optical component OPT of an arm is read from its receiver flux maps at camera vertex x1 (OPT1) and at a second
  receiver x2 reached by cosine sampling (OPT2). It is added as a disjoint path set: frame = N + OPT.
- Paths outside the evaluated scope remain in the reference residual Q − N − OPT(B0):
  - room light entering the domain;
  - optical transport after two or more diffuse bounces;
  - the camera-seen domain surface.
- An ownership check requires that residual to be non-negative within noise.
- A null-optics control (an η = 1 domain) must reproduce exactly the direct light that it removes as a shadow.

## 7. Rigid-edit reuse contract

Under a rigid placement change, the following are reused unchanged:
- the domain identity;
- the learned parameters;
- the object-local tables (C1).

Only these are updated:
- the world/local mapping;
- the external illumination (new source atoms);
- the external flight and visibility to the receivers.

Nonrigid deformation, nonuniform scale, changed η / σ_a / α, or changed internal geometry would alter the intrinsic
response and are outside the reuse claim.

## 8. Open questions recorded before evidence

- Whether an explicit composition with lattice interior states can preserve concentrated structure.
  - Development: it conserves energy but spreads a sphere caustic.
- Whether the H2 source encoding (7×3) is adequate for concentrated optical sources.
  - Development: B0a loses most of the caustic structure; the refined 7×7 encoding loses less.
- Whether the learned branch response generalises to held lights, beams and rigid edits with a meaningful rendered effect.
- Production external coupling, scene-wide transfer, room light entering the domain, and cost at the 10 / 15 / 20 ms
  targets are separate tracks.

## 9. WL128 results

To be appended by WL128 after the frozen run (append-only).

**2026-12-13 KST, protocol `opt128_v1` + Amendment 1 (frozen; run head `de2c46ad`).** Full evidence and numbers are in
the [WL128 worklog](../worklogs/128_WORKLOG_OBJECT_LOCAL_BOUNDARY_TO_BOUNDARY_FUNCTIONAL_OPTICAL_TRANSPORT.md). The
reviewer package is in `evaluation/128/`.

- **Measured.**
  - The two-sided boundary contract and the oracle hold (V1).
  - The explicit lattice composition's ledger closes. B2f matches the oracle except on the prism at two lights, the TIR
    resampling effect (V2 CONDITIONALLY_SUPPORTED).
  - The learned response C3 passes G_C on the slab and both spheres. In actual rendering it recovers the oracle
    improvement (R ≈ 1.0, V10 SUPPORTED on those fixtures), and it is reused bit-identically after a rigid edit
    (V12 CONDITIONALLY_SUPPORTED; the prism edit was not run).
- **Not supported.**
  - V8 (prism G_C validity: learned-contract superposition 4.4e-5 > 1e-9; one rough-sphere seed misses beyond-C4).
  - V4 (family-level TRT / TRkT spatial error > 0.15 on the prism and rough sphere; B2f misses on the prism).
  - V3 (correspondence and receiver placement).
  - V6 (the 7 × 3 H2 source interface is inadequate on every fixture; 7 × 7 only on the slab).
  - Central: NOT_SUPPORTED.
- **Post hoc (labelled, not a gate change).** The prism superposition value is float32 kernel selection by batch row
  count; fixed-shape evaluation of the same network gives 7e-17. The prism's rendered and edit behaviour is unmeasured.
- The contract is not adopted, and no successor is authorised.

## 10. WL130: internal optical transport inside the H2 chain (2026-12-14 KST; in progress)

Appended by WL130; §1–§9 are unchanged. Full record:
[WL130 worklog](../worklogs/130_WORKLOG_MEDIUM_AWARE_COMPOSABLE_H2_TRANSPORT.md).

**Direction (owner-approved).** The object-level compiled optical MLP (WL128 C3) is no longer the primary development
architecture. WL130 instead tests internal optical transport as repeated composition of a learned interface-level H2
boundary response: exterior reflection, entry transmission, interior reflection and exit transmission. These are joined by
a geometry-only internal chord coupling. The learned response consumes its own outputs from order to order, up to 64
orders.

**Historical arms kept.** WL128 C3 is kept as historical evidence and as a comparison arm. The WL128 C1 scalar table and the
B2 lattice composition are kept as controls.

**Ownership.**
- Every boundary event goes through the response interface.
- The internal coupling carries only the in-medium chord, with Beer attenuation.
- Exterior coupling is exact flight to the receivers.
- The BOUNCE family (source → opaque → dielectric → receiver) is the witness that the same interface carries indirect light
  into and out of the medium.

**Rigid-edit contract.** Unchanged from §7. Interface parameters and the object-local chord geometry are reused; only the
world mapping and the external source state are updated.

Results follow after the frozen run.

**Result (2026-12-14 KST; protocol `mch130_v1` + Amendment 1; batch closed).** Central verdict **SUPPORTED** (V1–V12
SUPPORTED, V13 CONDITIONALLY_SUPPORTED). The scope is four convex homogeneous fixtures (glass slab, tinted absorbing prism,
smooth sphere, rough sphere) and two interface materials.

**Interior transport.** Repeated composition of the learned interface response, joined by the geometry-only chord
coupling, matches the physical composition for every interior family:
- prism TRT / TRkT ≤ 2.7e-4;
- prism total-internal-reflection (TIR) share 0.69 with tir_rel ≤ 1.8e-5;
- rough sphere TRT / TRkT 0.09–0.10 against a gate of 0.15;
- per-order flux in every order group (R, k = 0..6, ≥ 7).

**Comparison with WL128 C3.** The interface network (about 10 k parameters) beats the WL128 object-level response
C3 (570–590 k parameters) on every fixture and configuration family:
- prism TRT / TRkT: C3 0.08–0.26;
- prism beam / TIR configurations: C3 0.05–0.24, C2 ≤ 3e-4.

**BOUNCE.** The family source → opaque → dielectric → receiver is carried through the same interface, with bias against
B4 ≤ 0.017.

**Actual rendering.** C2 equals the oracle frame within ROI bias 0.004 (R 0.999–1.005). The unowned residual
Q − N − B0 and the object's own camera appearance are shared by every arm.

**Rigid edits.** Edits with frozen weights reuse the interface networks and the object-local chord unchanged:
- changed-region error 1e-6–0.012 (FIX);
- stale error 0.55–2.57;
- moved-scene R 0.999–1.001.

**Not tested.**
- Non-convex, nested or multi-medium domains.
- Spatially varying interfaces.
- Learned smooth directions: smooth directions are analytic in this contract.
- BMW27 Glass, which stays downstream and is not authorised.

Nothing is adopted. No successor is authorised.

## 11. WL130A: camera-side use of the interface response and RGB (2026-12-14 KST; completed)

**Owner-approved priorities (2026-12-14, recorded as given).**
1. Complete camera-visible optical appearance and RGB validation before BMW27 Glass.
2. Continue quality development alongside gradual representation and execution-cost reduction.

**Contract facts recorded before evidence.**
- The interface response is colourless: it returns scalar weights. RGB enters through the atom flux, the per-channel
  Beer attenuation in `C_int`, and the receiver albedo.
- The learned rough response samples a facet slope but exposes no density. A camera-side readout can use it only as a
  reciprocal adjoint (forward sampler applied from the camera direction); camera-side NEE or MIS is not available.
  WL130A measures the consequence; it does not change the network.
- Smooth camera weights can be evaluated in the light direction: the reflection uses the camera incidence, and the
  transmission uses the reversed refracted direction on the opposite side. No reciprocity of the learned split is
  assumed. The radiance factor (n_cam / n_cont)^2 cancels over closed excursions (camera and continuation both in air).

Narrative: `docs/worklogs/130A_WORKLOG_CAMERA_VISIBLE_OPTICAL_APPEARANCE_AND_RGB_TRANSPORT.md`.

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

## 12. WL130B: historical concentrated-transport information loss (2026-12-15 KST; completed)

**Question.** Does the frozen WL130 / WL130A composition preserve the concentrated transport that the historical native
ECRO scalar chain lost? The benchmarks are the WL119A sphere floor caustic and the WL119B lens through-focal region, with
the WL123A ROIs.

**Evidence facts** (protocol `hist130b_v1`, freeze `3bcd37f8`, Amendments 1–2 execution only).
- Matched families: tagged subsets of the historical estimator that equal the WL130 families. They are sphere class-2
  BOUNCE1 and lens class-1 FIX through the lens; each complement adds up exactly.
- The historical scalar chain loses these families: eps 0.504 / 0.713, energy 0.69 / 0.29, peak 0.25–0.44.
- The WL130 composition, with the physical response and with both frozen learned seeds, matches the exact probe:
  - eps 0.000 (SE 0.005 / 0.003);
  - energy 1.00;
  - centroid ≤ 0.7 mm.
  This is at least as good as the historical uniform fine oracle.
- The loss is object-side scalar-state resolution. It is not camera-side transmission, direct emitter visibility or
  missing paths, since the fine oracle on the same paths recovers 0.98 of the energy.
- Coverage of the class HIGH by the matched families: 0.908 (sphere), 0.887 (lens). The remainder is an unevaluated gap.
- Minimal lens adapter: a convex two-ball / 384-plane domain equal to the historical flat-shaded rim. No general mesh
  mechanism was added.

Verdicts: V1–V4 SUPPORTED, V5 CONDITIONALLY_SUPPORTED. Scope: smooth dielectrics only (learned split ≈ Fresnel to
1e-5); no rough interface. Narrative: `docs/worklogs/130B_WORKLOG_HISTORICAL_TRANSPORT_INFORMATION_LOSS_REGRESSION.md`.
Nothing is adopted.

## 13. Execution reuse for the qualified smooth response

Within one smooth camera excursion, identical inputs to the same deterministic frozen response can share the one
evaluation of directions and weights. The interface side, response identity, and input state are part of the reuse
contract.

Under a fixed transport geometry, fixed emitter support, fixed sampling schedule and fixed medium state, each
emitter's FIX and BOUNCE maps can be constructed on unit RGB and recomposed componentwise before the historical
FP32 cast, half aggregation and source sum. The basis retains each colour channel even when a particular edit sets
one channel to zero. The cache identity includes the emitter placement, room texture, domain and placement,
response and sampling schedule. A changed source position, domain pose or material needs a matching basis
rebuild. The demonstrated validity is for the smooth response and per-channel Beer attenuation in the measured
workloads. [WL133A worklog](../worklogs/133A_WORKLOG_FIDELITY_PRESERVING_EXECUTION_OPTIMIZATION.md).

## 14. Object-local finite composition after WL134

For a smooth sphere, each current exterior entry determines an incidence plane and a first interior chord. Subsequent smooth
internal reflections preserve the incident cosine and chord length. A finite compiled operator can evaluate the frozen
response at the current entry and first interior incidence, then generate every order's continuous outlet by rotating in
that query's plane. It preserves the direction at the outlet, branch tag, RGB Beer attenuation and finite-order ownership.
This reuse applies to new entry queries. Rigid motion still requires new source samples, exterior intersections and
receiver accumulation. Changes of optical medium require a new binding. The argument does not extend to capped lenses,
prisms, rough interfaces or general meshes.

A separate smooth forward-map policy can bound discarded radiometric mass per input RGB channel by tracking remaining
continuation throughput. The finite passivity bound tolerates total internal reflection and does not establish local
relative image error. A sampled order-resolved profile can also approximate the response weights while retaining
continuous sphere correspondences. Its storage and interpolation trade-offs must be compared with the invariant
compiled path. None of these experiments changes the established optical transport ownership or adopts a representation.
[WL134 worklog](../worklogs/134_WORKLOG_INTERNAL_OPTICAL_TRANSPORT_ECONOMICS.md).

## 15. General CoFLO execution requirement

The owner requires a common execution mechanism across supported optical geometries for a general CoFLO improvement. Geometry-dependent operators and geometry-specific backend implementations may supply the interactions of their admitted domains. A shortcut that relies on a particular shape provides evidence for that shape only. General execution evidence must use the same diagnostic and comparison method across fixtures, preserve the ordered spatial-angular exit measure, and identify any backend limitations separately. The [WL134A diagnostic](../worklogs/134A_WORKLOG_GENERAL_OPTICAL_EXECUTION_OVERHEAD_ATTRIBUTION.md) uses the retained general pipeline for this comparison.

Geometry addressing owns the mapping from the current hit and direction to the boundary and receiver addresses under the active partition and coordinate conventions. Geometry-carrier storage owns how these addresses refer to coefficient state. Exact device-side execution must preserve the current discrete addressing, continuous optical correspondence, and branch accounting. A descriptor may carry partition metadata and local frames without depending on a particular carrier layout. Future carrier compatibility requires independent validation. [WL134B worklog](../worklogs/134B_WORKLOG_GEOMETRY_GENERAL_DEVICE_SIDE_OPTICAL_ADDRESSING.md).
