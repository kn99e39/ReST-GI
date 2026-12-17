# Unified ECRO Framework Integration (WL132): architecture and integration candidate inventory

Status: **experimental integration candidate, not adopted.** WL132 closed on 2026-12-17 with central verdict NOT_SUPPORTED (worklog §8). This document records the integrated architecture that WL132 builds
and qualifies. It is not a production decision. Execution evidence, measurements and verdicts belong to
`docs/worklogs/132_WORKLOG_UNIFIED_ECRO_FRAMEWORK_INTEGRATION.md`. The frozen conditions live in
`experiments/ecro_int132/protocol/`.

Created 2026-12-14 (Stage A). Sections marked *(Stage A design)* are the design the protocol freezes. Any later change to them is
made through a labelled amendment.

## 0. Authorisation, owner decisions and track ownership

- **Briefs:** the owner's "WL132 (provisional) Unified ECRO Framework Integration" brief and "WL132 Amendment 1, Reconstruction &
  Denoising Integration Scope Clarification", both pasted 2026-12-14. The amendment arrived before any protocol freeze, so its
  requirements are part of the primary protocol, not a later amendment.
- **Batch class:** regular numbered batch (a new integration architecture decision). WL131 is a separate session's batch, still
  running at the time of writing.
- **Owner decisions taken during Stage A (2026-12-14):**
  1. Placement: **local RTX 5080, single machine**. BMW27 NoGlass is built and run under WSL (ext4), because the Windows
     checkout loses meshes to case collisions.
  2. LR3 scene-level H2 consists of three parts:
     - a minimal functional head extension of the existing ECRO generator (`model86`);
     - a within-patch geometric chart on the existing B0 patches. This is an adapter, not a replacement of the carrier;
     - new pointwise (x, ω) functional targets from the qualified physical probe estimator.
  3. Mixed opaque/dielectric scene: the **D01 room**, with the integrated H2 generator trained there and the existing WL130
     convex dielectric domains kept.
- **Owner-approved development directions recorded by the brief:**
  1. Advance beyond WL130A without a separate quality-closure batch on the limited optical fixtures.
  2. Complete the framework integration before general mesh optical-domain development.
  3. Keep BMW27 Glass as the downstream integration milestone.
  4. The main development session owns the geometric relation architecture.
  5. The H2/Dielectric track owns transport representation and response requirements.
  6. Continue representation and execution-cost reduction alongside quality development.
- **Track ownership consulted on 2026-12-14 (cross-session messages; facts only):**
  - The WL131 session owns `experiments/ecro_gr131` and B1-QP. B1-QP is not adopted outside WL131, and that session plans no
    further interface. It has no record of an approved training objective after WL127A.
  - The H2/Dielectric session closed WL126D (12c24f8c), WL130 (1509889c) and WL130A (e6ede631). Its packages and raw results are
    read-only for WL132.
- The levels below are distinct and are never treated as equivalent:
  - owner-approved development direction;
  - implemented experimental candidate;
  - qualified integration capability;
  - production adoption decision. No production adoption decision is authorised.

## 1. Integration base and source revisions

- Integration base: `ecro_lr3_adapter` at **e6ede631** (WL130A close-out; clean tree; equal to origin, 0 unpushed at audit time).
- The WL131 Amendment 1 commit 8a7c89e6 is an ancestor of the base. WL131 primary evidence is still running; no WL131 module is
  imported live (see §6).
- Every imported mechanism's revision is recorded in `experiments/ecro_int132/protocol/sources132.json` at freeze time. The
  source of the record is `git log -1 -- <path>` with LF-normalised sha256.

## 2. Integration candidate inventory *(Stage A)*

This section condenses the inventory. The full per-candidate audit lists:
- paths and entry points, revision, responsibility, state I/O, conventions, training, parameters and geometry needs;
- runtime dependencies, checkpoints, qualification scope, known failures and conflicts;
- effort and risk, disposition and reason.

It is in `docs/plans/wl132_integration/CANDIDATE_INVENTORY_FULL.md`, generated from the Stage A audit. The audit raw data is in
`results/int132/stageA/`. Dispositions use the brief's classes.

### 2.1 Native ECRO lineage

| Candidate | Origin | Disposition | Reason |
|---|---|---|---|
| ECRO BASE generator `model86.ECRO` (735,664 params) | WL86 | INTEGRATE (unchanged, wrapped) | Behind every native checkpoint. Imported unchanged so that historical hash checks hold. |
| `gen117.Gen117` exact optimised execution | WL117 | INTEGRATE_WITH_ADAPTER | Exact (≤1.3e-7) execution behind the same interface. Optional engine. |
| Native relation (64 bins × κ8, LR3 B0 `mesh102` / `pt114a`, WL86 `scene86` / `pt86`) | WL86 / WL102 / WL114A | INTEGRATE_WITH_ADAPTER | Default production-compatible coupling backend (§6). |
| Native source `s[N,64,3]` (incident irradiance by bin) | WL86 / WL114A | INTEGRATE | Scalar source state. A spatially resolved variant feeds H2 (§4.2). |
| NEE probe target estimator (`f2`/`fh`/`fhF`; `field_components` / `field_deep`) | WL86 / WL114A | INTEGRATE | Qualified physical estimator. H2 targets are its pointwise form (§5). |
| VDEN OWN objective (`loss114c`, g = 0.5) | WL92A / WL114C | INTEGRATE (reproduction recipe, labelled non-adopted) | No adopted replacement exists after WL127A. OWN + NEE is preserved as the historical baseline. |
| SUM objective | WL86 | PRESERVE_AS_NATIVE_BASELINE | Historical. Note that the WL126D E2 cohort's native base is a SUM checkpoint. |
| LR3 dataset generator `gen114a` (+`fast118b` option) | WL114A / WL118B | INTEGRATE_WITH_ADAPTER | Extended to emit pointwise single-flight samples (§5). |
| Native training entry `train114c` (+ `train118c` instrumentation) | WL114C / WL118C | INTEGRATE_WITH_ADAPTER | Native control training and instrumentation reused. |
| Native renderer frame (LOW = E1 + E2 explicit, HIGH = thr(x1)·B[x2]) | WL86 / WL114A / WL117 | INTEGRATE | Frame contract of the integrated renderer (§7). |
| WL117 runtime `rt117_lr3` (B1/B2/B3) + `env117` | WL117 | INTEGRATE_WITH_ADAPTER | LR3 tracing backend and XRI adapter host. |
| WL101 dynamic runtime `rt101` | WL101 | INTEGRATE_WITH_ADAPTER | scene86 dynamic parity only. No mesh dirty rule exists. |
| ER material conditioning (`mat_states` rows) | WL83 / WL92A | INTEGRATE_WITH_ADAPTER | Generator material input, unchanged. |
| LR3 `VDEN_F_10202` checkpoint + data | WL114C | PRESERVE_AS_NATIVE_BASELINE | Stage B parity anchor and XRI LR3 binding. |
| WL100 near / sss, WL86 SUM, WL92A OWN checkpoints | WL86 / WL92A / WL100 | PRESERVE_AS_NATIVE_BASELINE | The WL92A `.pt` files are not local (LabServer63), so they are not required. |
| `tracer_d01.render_b` / camera Q decomposition (R0 / R1, EMITVIS, dmed) | WL119A | PRESERVE_AS_PHYSICAL_CONTROL | D01 tagged physical reference (§7.4). |
| Physical oracle tables, deep camera reference | WL114A | PRESERVE_AS_PHYSICAL_CONTROL | C0 reference. |
| ECROL4 / CAR-16 refined-HIGH variants | WL113 / WL115 | DEFER | Not part of the H2 integration. The native SSS CAR lineage stays a native baseline through XRI SSS. |
| MIS target estimator (WL118J/K, WL127/127A) | WL118J / WL127 | DEFER | Not adopted. Starting a training-estimator campaign is not authorised. |
| WL102 area-input floor / VLR knobs | WL102 | REJECT_FOR_CURRENT_INTEGRATION | Superseded recipe knobs. |

### 2.2 BMW27 learnability lineage

| Candidate | Disposition | Reason |
|---|---|---|
| Authenticated Smooth NoGlass BMW27 (N = 19,882) and the WL127 panel fixture (19,951) | INTEGRATE_WITH_ADAPTER | Stage F benchmark, built under WSL ext4 on the 5080. |
| `train118c` BASE recipe, VDEN OWN, point-light NEE estimator | PRESERVE_AS_NATIVE_BASELINE | Native control. |
| PRD denominator (WL118C) | REJECT_FOR_CURRENT_INTEGRATION | Not adopted. |
| Diagnostic arms (scale-free, no_gm, …) | DEFER | Not part of the integration. |
| Per-step instrumentation, collapse / dead-output stop rules, OWN-scale diagnostics, independent evaluator ladder | INTEGRATE_WITH_ADAPTER | Stage F monitors and stops. |
| Conditional area-light estimators, WL118J/K MIS references | PRESERVE_AS_PHYSICAL_CONTROL | References only. |
| WL127A phase-B matched native control, WL118C/D evidence | PRESERVE_AS_NATIVE_BASELINE | Historical evidence (LabServer69 / 3090). Cross-machine reuse is labelled (§10). |

### 2.3 H2 functional transport lineage

| Candidate | Disposition | Reason |
|---|---|---|
| WL125B functional source encoding α (hat moments of point-sampled irradiance) | INTEGRATE_WITH_ADAPTER | Generalised to a spatially resolved source on any carrier with a chart (§4.2). Point/spot-only acquisition is replaced by emitter-agnostic point sampling. |
| WL126 local441 outgoing port and P4L linear incident projection | INTEGRATE_WITH_ADAPTER | The integrated H2 state is a member of this family (spatial hats × within-bin angular hats), with resolution as a configuration (§4.1). |
| WL126D learned functional sender FF (per-cohort dense kernel) | PRESERVE_AS_NATIVE_BASELINE (cohort-scoped regression asset and learned control) | Not scene-level: one network per cohort and material, no material input. The integrated scene-level H2 is the generator head (§4.3). |
| WL126D learned receiver (terminal functionals `T[r,21]`) | PRESERVE_AS_NATIVE_BASELINE (regression only) | Terminal. It is not reinterpreted as a composable outgoing state (§4.4). |
| WL126D Stage C1 checkpoints (44 files; SYN/SYNL collapsed to zero) | INTEGRATE_WITH_ADAPTER as frozen regression assets | Historical-learned regression through the framework (Stage C, WL86 room). SYN/SYNL are flagged vacuous. |
| WL126D dense coupling apparatus, physical estimators, 21-functional workload | PRESERVE_AS_PHYSICAL_CONTROL | C4 dense-coupling capacity control and physical substitution. |
| WL126D scalar SS chain and rank ablations | PRESERVE_AS_NATIVE_BASELINE | Learned controls. |
| WL126D render harness (HIGH = REST + COH + TAIL) | INTEGRATE_WITH_ADAPTER | Its ownership split (single flight replaced, tail native) is the template for §7. |
| `backend125.configure` "5080" assert | INTEGRATE_WITH_ADAPTER | The 5080 is the execution machine, so the assert holds. It is recorded, not removed. |
| WL125 IBFT, WL125B SourceGain/FSR9, WL126 patch-wide SH bases, WL126C Stage C learned pair | REJECT_FOR_CURRENT_INTEGRATION | Failed or superseded families, not promoted (brief §3.1). |
| WL125A B4/B7 block response | DEFER | No integration role. |

### 2.4 Optical lineage (WL128 / WL130 / WL130A)

| Candidate | Disposition | Reason |
|---|---|---|
| Convex homogeneous optical-domain backend (`optics128.Domain`, `scene128.Placement`, `ports128`) | INTEGRATE_WITH_ADAPTER | Optical domain backend. Convex, single domain per scene (scope limit). |
| Common boundary interface `K.interact` (medium / side aware) | INTEGRATE | Unchanged. |
| LearnK SMOOTH / ROUGH (WL130 C2 seeds 13001 / 13002, frozen) | INTEGRATE_WITH_ADAPTER | Adapters: a material-identity guard (ior / alpha equal to the training material, which LearnK does not check), and `Net.eval_fixed` kept for batch invariance. |
| PhysK exact interface physics | PRESERVE_AS_PHYSICAL_CONTROL | D2 / D4 physical substitution arms. |
| PriorK structural prior | PRESERVE_AS_PHYSICAL_CONTROL | Historical control. |
| Concentrated atom state + `compose_atoms` (order-separated, Beer, repeated composition) | INTEGRATE_WITH_ADAPTER | Adapter: a capture sink that returns world-space exit atoms to the framework (§4.5). |
| `compose_moments` (H2 moment entry) | PRESERVE_AS_NATIVE_BASELINE | Measured inadequate for concentrated transport (WL128 V6, WL130). |
| BOUNCE scalar Lambertian RoomState witness | PRESERVE_AS_PHYSICAL_CONTROL | It is never presented as learned composition. It is replaced by the H2 outgoing query (§4.5). |
| WL128 exact oracle B0, Mitsuba check | PRESERVE_AS_PHYSICAL_CONTROL | References. |
| WL128 C3 object-level learned branch response, C1 scalar tables | REJECT_FOR_CURRENT_INTEGRATION | Failed or superseded (brief §3.1). |
| WL128 B2 / B4 lattice and CorrTable | PRESERVE_AS_PHYSICAL_CONTROL | Historical controls. |
| `opaque130` OpaqueK wrapper (WL126D sender behind the boundary interface) | PRESERVE_AS_NATIVE_BASELINE | A FLOOR-group regression only, never an actual composition. |
| WL130A EMIT (exact emitter readout) | INTEGRATE | Global EMIT term (§7). |
| WL130A first-hit frame assembly | INTEGRATE_WITH_ADAPTER | Replaced by the event-tagged global camera estimator (§7). Kept as a control. |
| Smooth camera-side excursion (`smooth_chain`) | INTEGRATE_WITH_ADAPTER | With an exact event index per exit. |
| Rough camera-side excursion (adjoint use of the forward sampler) | DEFER (diagnostic arm only, qualified scope of WL130A) | Has no density. General adjoint correctness is unresolved and is not claimed. |
| Exit continuation (`walk_pt86` from arbitrary rays) | INTEGRATE_WITH_ADAPTER | Replaced by the event-offset framework continuation (§7.2). Kept as a control. |
| Room-first OPT receiver maps (family resolved) | INTEGRATE_WITH_ADAPTER | x1 readout of optical exits. Family-resolved layout (`render128.opt_readout`) restored. |
| QD tagged reference | PRESERVE_AS_PHYSICAL_CONTROL | Event / family tags merged with the `tracer_d01` ev0 / dmed counters (§7.4). |
| RGB transport and absorption (colourless K, per-channel Beer, RGB sources) | INTEGRATE | Unchanged. |
| WL130A evaluation harness | PRESERVE_AS_PHYSICAL_CONTROL | Regression. |

### 2.5 Geometry, addressing and relations

| Candidate | Disposition | Reason |
|---|---|---|
| B0 world-grid carrier + native relation (LR3), WL86 analytic carrier, D01 analytic rect layout | PRESERVE_AS_NATIVE_BASELINE, served as the **default coupling backend** | The current production-compatible relation. |
| B1 persistent object-local carrier, B1-Q canonical addressing (WL129A) | INTEGRATE_WITH_ADAPTER (backend slot only, not default) | Qualified carrier lineage. Native checkpoints on B1-Q would be a labelled relation mismatch. |
| B1-QP (WL131 Amendment 1), WL131 discovery R3, quadrature R4, persistent lifecycle | UNRESOLVED / DEFER | WL131 is still running. Its interface is not frozen. WL132 provides the backend boundary only (§6). |
| A1 adaptive partition | REJECT_FOR_CURRENT_INTEGRATION | WL129 negative. |
| Legit stored-state invalidation rule (`inval129a.legit_rule`) | INTEGRATE | Conservative relation invalidation for the rebuild policy. |
| WL126 dense physical banks, B1-Q dense hashed-iid reference | PRESERVE_AS_PHYSICAL_CONTROL | Dense coupling capacity controls (C4). |
| `geom121` analytic float64 dielectric geometry | INTEGRATE_WITH_ADAPTER (D01 room geometry only, through the optical backend) | Analytic D01 room for exit-atom flights. |
| WL128 optical port addressing and exterior gather | DEFER | Replaced by direct exit-atom flights (§4.5). |

### 2.6 Reconstruction / denoising (Amendment 1)

| Candidate | Disposition | Reason |
|---|---|---|
| RAW pass-through and renderer-adapter contract (`pipe_r117.Pipeline`, frame `(9,H,W)` = [E1, E2, HIGH], `.revision`, `guides()`) | INTEGRATE_WITH_ADAPTER | The integrated renderer implements the adapter contract. The adapter registry is extended beyond `{rtsss_r117, rtlr3_r117}`. |
| U (CT-AK; LOW/HIGH + geometry/material guides) | INTEGRATE_WITH_ADAPTER (checkpoints preserved) | Inputs are geometry-only guides plus LOW/HIGH. Semantically consumable on H2 frames. The checkpoint binding is to the native snapshot, so H2 use is a labelled transferability evaluation (§8). |
| G (TCK + edir) | INTEGRATE_WITH_ADAPTER (checkpoints preserved) | edir is BSDF-free direct irradiance (geometry + light), unchanged under H2. The binding caveat is the same as U. |
| T (TCK + edir + R1) | INTEGRATE_WITH_ADAPTER, conditional on R1′ qualification | R1 is the learned outgoing radiance of events ≥ 2 at the primary vertex toward the camera. The H2 functional equivalent R1′ (§8.2) is defined and qualified. Otherwise T is reported unsupported. |
| D (deranged R1 research control) | PRESERVE_AS_NATIVE_BASELINE (research control, never ordinary execution) | Derangement is reproduced on R1′ only as a control. Not redesigned. |
| CT-AK, TCK fused operators, SCF-9, field statistics | INTEGRATE | Stack-local torch / Triton operators, unchanged. |
| Guide / descriptor acquisition (4×4 lattice keys, normal, depth, valid fraction, albedo, edir, R1) | INTEGRATE_WITH_ADAPTER | Acquired from the same scene / camera / transport state as the integrated frame. A D01 acquisition adapter is needed. |
| Activation / residency / cache contract (one active network / graph / guide slot) | INTEGRATE_WITH_ADAPTER | Revision tuple extended with the H2 transport and optical-state revisions (§8.3). |
| Checkpoint manifest + external store (60 + 12 files, sha-verified) | PRESERVE_AS_NATIVE_BASELINE | Unchanged. Store `C:\Projects\restgi_artifacts\ecro_recon_xri\store`. |
| R3C / R3U anchors, M arm | PRESERVE_AS_NATIVE_BASELINE | Historical. |
| Temporal history (WL111) | DEFER | Not wired in WL118A. Out of scope. |
| WL118A validation harness | PRESERVE_AS_PHYSICAL_CONTROL | Native preservation regression (Stage B). |

### 2.7 Execution environment

| Candidate | Disposition | Reason |
|---|---|---|
| `rest_rt117_venv` + Mitsuba 3.9.1 / Dr.Jit 1.5 + triton-windows (XRI, LR3 runtime) | INTEGRATE_WITH_ADAPTER | "new" stack profile (§9). |
| `external/8dna26/.venv-cu128` Mitsuba 3.5.1 / Dr.Jit 0.4.6, torch 2.8 (D01, optical, H2 historical) | INTEGRATE_WITH_ADAPTER | "legacy" stack profile (§9). |
| LR3 3.6.4 TransGI venv | PRESERVE_AS_NATIVE_BASELINE | Historical LR3 data and training stack. |
| WSL Linux Mitsuba for BMW27 | INTEGRATE_WITH_ADAPTER | Stage F only. |
| `rest_ecro_live` packaged viewer | PRESERVE_AS_NATIVE_BASELINE | Not touched. |
| Historical standalone regression scripts | INTEGRATE_WITH_ADAPTER | Run as subprocesses in their own stacks. The frozen tolerances are not reopened. |

## 3. Framework structure *(Stage A design)*

Implementation package: `experiments/ecro_int132/`. It imports the historical packages read-only and wraps them. It never edits
them. The framework separates the following boundaries explicitly:

```
SceneSpec ──► SceneBackend (carrier, chart, tracer, emitters, camera, physical reference)          [per scene: LR3 / D01 / WL86 / BMW27]
              │
              ├─► RelationBackend (generate / trace / sender endpoints / invalidate / rebuild)       [native default; dense control; B1 slot]
              ├─► SourceState      s (scalar) and σ (spatially resolved functional source)
              ├─► Generator        ECRO-native (model86, unchanged) | ECRO-H2 (model86 + functional head) → intrinsic response factors
              ├─► Transport        flight(s): sender state → coupling → receiver incident state → response → outgoing state
              │      ├─ OpaqueState     scalar B [N,64,3]   |  functional b [N,S,64,A,3]
              │      ├─ OpticalDomain   WL130 K (frozen LearnK / PhysK) + compose_atoms → exit atoms
              │      └─ Converters      H2 outgoing query → entry atoms;  exit atoms → receiver incident functional
              ├─► CameraEstimator  single sampler, global R0 event counter, EMIT / LOW / HIGH ownership, component tags
              ├─► RAW frame + reconstruction information (frame [E1,E2,HIGH] + EMIT + tagged components, guides, revisions)
              └─► Optional reconstruction (XRI RAW / U / G / T; D research only) → final frame
Training:  TargetGenerator (physical probes, pointwise) ─► Trainer (OWN-family loss adapter) ─► checkpoints (+ provenance)
```

Every state object carries a provenance record. The record holds the producer, checkpoint hash, geometry, source, camera and
transport revisions, the representation and its basis. Every operator logs the provenance of each state it consumes. Witness
reports are assembled from these records, not from prose.

## 4. Common transport-state contract *(Stage A design)*

Coordinates: z = (surface, side, medium, x, ω). This is a physical contract, not a data structure. Opaque surfaces are front
side / air. Dielectric interface states carry side ∈ {outside, inside} and medium identity.

### 4.1 Opaque states

| State | Quantity / units | Basis / measure | Support |
|---|---|---|---|
| Native source `s[N,64,3]` | incident irradiance by incident bin (cosine included), W m⁻² per bin, RGB | equal-solid-angle bins (4 cos rings × 16 azimuth) in patch frame (t, b, n); patch-area average | patch, front hemisphere |
| Functional source `σ[N,S,64,3]` | incident irradiance by bin at spatial node s (hat-weighted area average) | spatial hats h_s(u,v) on the patch chart (§4.2), partition of unity: Σ_s m_s σ_s = s, with node masses m_s | patch × bins |
| Native outgoing `B[N,64,3]` | outgoing radiance averaged over patch area × bin solid angle | bins | patch |
| Functional outgoing `b[N,S,64,A,3]` | outgoing radiance hat coefficients: L(x, ω) = Σ_s h_s(x) Σ_α g_α(ω) b[s, bin(ω), α] | spatial hats × within-bin angular hats g_α on the bin's (cos, φ) rectangle; bin mean = native-compatible scalar | patch × bins |
| Incident functional `e[N,S,64,3]` | incident radiance-weighted irradiance per bin at spatial node s (hat projection of gathered radiance with cos·dω/κ) | same spatial hats; per-bin angular moments only where the receiver head consumes them | patch × bins |

- **Node masses and the functional source (implementation decisions before the freeze, 2026-12-14).**
  - Node masses m_s are exact: analytic tents on D01 rectangles, and exact clipped-polygon integration over the mesh pieces on LR3.
  - A node is active iff its raw mass is ≥ M_MIN = 0.02. Hats are renormalised over the active nodes (h~), with masses m~.
  - σ_s is the hat-weighted area average of the incident field. It is estimated on its own dense quadrature (256 area-stratified
    points per patch) and rescaled per (patch, bin, channel) so that Σ_s m~_s σ_s equals the unchanged native s exactly.
  - So σ inherits the native s error, and the functional and scalar arms see the identical scalar source.
  - For several lights, σ is the sum of the per-light σ.
- Resolutions S (spatial) and A (angular) are configuration, not invariants. Primary values: S = 3×3 bilinear nodes and
  A = 3×3 within-bin bilinear nodes.
- These values are fixed prospectively from a memory budget, not tuned: the LR3 b for one light is 8,051·9·64·9·3·4 B ≈ 0.5 GB.
- Native scalar mode is the S = A = 1 special case. Its outputs must equal the native generator bitwise (Stage B / C2 parity).

### 4.2 Within-patch chart (adapter, owner-approved)

- Patch frame (t, b, n), centroid c. Chart coordinates are (u, v) = ((p − c)·t, (p − c)·b), normalised by the patch's
  tangent-frame bounding box of its own triangles.
- The chart is a continuous geometric coordinate on the existing carrier. It replaces neither patch identity nor addressing.
- On the analytic WL86 and D01 rect layouts it equals the rectangle's own (u, v).
- **The `pt114a` `(a, b)` arguments are sample-space coordinates and are never used as a chart.**
- Qualification has three parts:
  - chart continuity and coverage on every patch, including non-planar mesh pieces;
  - hat partition of unity;
  - exact recovery of the scalar quantities in the S = 1 limit.

### 4.3 ECRO-H2 generator (minimal head extension)

- `model86.ECRO` is used unchanged for the tokens, the message rounds and the heads c, a, Q and P. It is imported, not edited.
- One new head φ (the "angular shape head") maps the existing per-(patch, bin) head input to non-negative within-bin angular hat
  weights φ[n,bin,r,α], with mean over α equal to 1 per latent channel r.
- Local response at spatial node s:
  - y_s = c·e_s;
  - b[s,bin,α] = Σ_r a[bin,r] · y_s[r] · φ[bin,r,α].
- The spatial structure comes from the incident field: surface response is local in x, so the same intrinsic response applies at
  each node.
- The within-bin angular structure is learned through φ.
- The bin mean of b equals the native formula exactly. The scalar action is therefore unchanged, and the functional degrees of
  freedom add information without changing it.
- Global Q/P tail: the native scalar term a·y_global, broadcast spatially and angularly uniform within the bin. It is labelled
  **broadcast** (§7.1) and is never presented as learned within-bin information.
- Learnable parameters: all native parameters plus φ. Nothing is frozen in scene-level training. Material response modules are not
  separately pretrained for the opaque H2 (material identity enters through the existing ER rows).

### 4.4 Receivers and composability

- In the integrated H2, every opaque patch is both receiver and sender through the same response: incident e → latent y →
  outgoing b.
- That outgoing state is a genuine composable state. It is queryable as L(x, ω) at arbitrary points (§4.5), it is the sender of
  the next flight, and it is read by the camera.
- The WL126D terminal receiver is not used for composition (§2.3).

### 4.5 Cross-representation converters

| Converter | Definition | Measured loss |
|---|---|---|
| H2 outgoing → optical entry atoms (witness A) | `couple130.bounce_atoms` with `room.lookup` replaced by the H2 query L(x, −w) = Σ_s h_s(x) Σ_α g_α(ω) b[...]. Atom flux = L·π·A_boundary/n (unchanged measure) | Against the physical outgoing radiance at the same atoms. Against the scalar-bin query (B[patch, bin]) as the averaged-state control |
| Optical exit atoms → opaque incident functional (witness B) | Each exit atom (o, w, flux) is flown to its first room hit x. It is deposited into e[patch(x), s, bin(−w in patch frame)] with hat weights h_s(x) and irradiance = flux·cos/area normalisation (exact flux conservation over a patch) | Deposited flux closure (exact). Against the physical exit irradiance at the same receivers |
| Optical exit atoms → x1 camera readout | The family-resolved OPT receiver maps (0.78 cm bins) read at the camera's first opaque vertex with the analytic Lambert ρ/π (D01 receivers are Lambert). **This is a declared analytic camera readout bridge**, not a learned response. A learned-readout arm (H2 response at x1) measures its effect | Reported as a bridge |
| Native scalar ↔ functional | Scalar = node-mass-weighted mean (exact). Functional from scalar = uniform broadcast, **always labelled broadcast** | Within-bin variance lost, measured |

The `compose_atoms` → world exit atoms path uses a duck-typed capture sink (`sink.put(fam, og, o, w, flux, ...)`) and
`pl.rigid.to_world_*`. Optical response checkpoints stay frozen.

## 5. Training targets and objective *(Stage A design)*

- **Native control**: `train114c` VDEN F on the existing authenticated LR3 data. This is the historical recipe, labelled
  non-adopted.
- **H2 single-flight targets**: the qualified `field_components` probe estimator (pt86 / pt114a rules, NEE, D01: the integrated
  ownership rule of §7.3). Each probe sample is recorded pointwise as (patch, u, v, bin, ω-in-bin, f2 value, validity) instead of
  being averaged per (patch, bin).
  - The estimand per sample is the outgoing radiance of probe event 2 at (x, ω), i.e. the camera event 3 family.
  - Sample counts per (patch, bin) are fixed before the freeze.
  - The bin average of these samples reproduces the historical f2 estimand (checked at the same seeds).
- **Tail targets**: the existing `fh` / `fhF` (scalar).
- **Loss adapter**: OWN-family. The functional prediction is evaluated at each sample's (x, ω), with the squared residual
  normalised by the same OWN denominator per (patch, bin) as the native loss.
  - The conditional mean is the minimiser, so the pointwise loss is consistent with the native bin-mean loss.
  - With φ ≡ 1 and S = 1 it reduces to the native single-flight term on the bin mean plus a constant variance term.
- **Identifiability witnesses**: held-out pointwise samples (independent seeds) and within-bin variance explained, measured
  against the scalar-matched control (§10, C3s).
- **Precision** is reported per sample type as standard error from replicate seeds.
- **No new objective hypothesis** is introduced. No OWN/MIS campaign is started.

## 6. Geometry coupling backend boundary *(Stage A design)*

`RelationBackend` interface:
- `generate(carrier, config)` produces receiver ray records: origin x_i, direction w, receiver chart (u, v), bin, quadrature
  weight. The weights use absolute native measure cos·dω/κ.
- `trace` returns the sender hit (patch, chart (u, v), outgoing bin, distance) or none. The class "optical domain" is a distinct
  terminal outcome.
- `invalidate(edit)` uses `inval129a.legit_rule`-compatible conservative dependencies.
- `rebuild` performs full regeneration.
- `selective_update` is optional and is reported unmeasured when the backend lacks it.

Backends:
- **native** (default): LR3 `pt114a.state_rays` (records origin and end); WL86 `pt86`; D01 `tracer_d01.state_rays`, extended to
  record origins, ends and the domain class.
- **dense** (diagnostic capacity control on selected receiver cohorts): more rays per receiver bin with the same measure.
- **B1-Q slot**: interface stub only. The WL131 B1-QP, R3, R4 and lifecycle code is not imported while WL131 is open. The
  boundary is designed to admit them later without changing the transport code.

Native relation counts are never scaled up to hide state incompatibility (brief §2).

## 7. Global physical event ownership *(Stage A design)*

### 7.1 R0 partition

- Camera radiance is L = EMIT + LOW + HIGH.
- EMIT is zero scattering events, i.e. the emitter seen directly.
- LOW is physical events 1–2. HIGH is events ≥ 3.
- Every opaque scattering and every dielectric interface interaction (reflection, entry, exit, internal reflection) is one event.
  Propagation inside a medium is not an event.
- **Terminology correction:**
  - The native "Single Flight" is camera event 3 and the native Q/P "Global" tail is camera events 4+. Both are inside HIGH.
  - LOW is never learned. It is the explicit E1 + E2.
  - The brief's phrase "Single Flight (LOW)" does not match the code. It is recorded here and does not change the convention.

### 7.2 Component support (integrated frame)

| Component | Support (paths) | Events | Owner |
|---|---|---|---|
| EMIT | camera → emitter, nothing between | 0 | exact emitter readout (WL130A EMIT; new in LR3 frames, a documented correction) |
| E1 | camera → x1 (opaque) → light via NEE (opaque shadow, domains occlude) | 1 | explicit physical |
| E2 | camera → x1 → x2 (opaque, the BSDF sample does not meet a domain) → light via NEE | 2 | explicit physical |
| HIGH-functional | camera → x1 → x2 → thr·b(x2, ω_{x2→x1}): the single-flight part of b at x2 (opaque-sourced incident from the relation flight plus optical-deposited incident) | ≥ 3 | learned H2 (or native scalar in native mode) |
| HIGH-tail | camera → x1 → x2 → thr·a·y_global(x2) (broadcast) | ≥ 4 | native Q/P (learned, scalar) |
| OPT@x1 FIX | light → domain chain (≥ 1 interaction) → x1 → camera (ρ/π readout) | 1 + k + … : family R → 2 (LOW), TT → 3, … | optical (frozen K) + declared Lambert readout |
| OPT@x1 BOUNCE | light → room y (opaque) → domain chain → x1 → camera, with the room outgoing from the H2 state | ≥ 3 | optical + H2 query |
| CAM | camera → domain chain (m interactions) → exit → continuation (EMIT-like emitter hit, E-like NEE at x, HIGH at x′, OPT at x), each term labelled by its total event count | m + … | optical camera excursion + framework continuation with event offset |
| Optical-deposited response | light/room → domain chain → y (deposited into e) → b(y) read later as a sender or at x2 | ≥ 3 at camera | witness B |

### 7.3 Ownership rule at optical domains (new, required)

**Any path segment that meets an optical domain boundary is owned by the optical subsystem.**
- Native and H2 relation rays end at domains and gather nothing from them.
- Native camera continuations (E2 BSDF samples) end at domains.
- Source and NEE shadow rays treat domains as occluders.
- Every family that arrives at an opaque vertex through a domain is produced by the optical subsystem:
  - FIX: from the lights;
  - BOUNCE: from the room's H2 outgoing state;
  - deposition: into the H2 incident state.
- The D01 training targets for H2 are generated under the same rule. The learned opaque transport therefore covers only
  opaque-only paths, and no learned table absorbs an optical family.

This rule removes the two double counts that the Stage A audit confirmed in the WL130A frame:
- BOUNCE family R against the native path "reflection off the dielectric, then NEE";
- rough FIX family R against native NEE at the rough dielectric vertex.

The WL130A frame is preserved unchanged as a historical control. Its overlap is quantified with the tagged reference, not
corrected retroactively.

Families lost by finite composition, by a finite number of room↔domain passes, or by the explicit event cut are omissions. They
are measured with the tagged reference. They are never absorbed into another component.

### 7.4 Tagged physical reference

`tracer_d01.camera` (Q estimator, R0 events, REACH / UNREACH, EMITVIS, dmed) and `qd_camera` (excursion tags) are merged into one
reference with these tags:
- global R0 event count;
- whether the path touches a domain;
- light-side family.

From this reference, each integrated component is compared with its own family reference, and overlap or omission is shown per
family. LR3 uses the pt114a deep camera reference (no domains).

## 8. Reconstruction subsystem (Amendment 1) *(Stage A design)*

### 8.1 Pipeline position

```
Transport renderer ─► RAW radiance (E1, E2, HIGH; EMIT and tagged components)
                   + reconstruction information (guides, descriptors, revisions)
                   ─► optional reconstruction (RAW / U / G / T; D = research control) ─► final frame
```

- RAW is the default and the primary transport evidence.
- RAW never runs reconstruction and never acquires reconstruction-only guides.
- EMIT, CAM and OPT have no slot in the historical XRI frame `[E1, E2, HIGH]`. Their assignment to the LOW / HIGH reconstruction
  inputs is an explicit ownership mapping:
  - EMIT is added after reconstruction and is never reconstructed;
  - optical LOW events go to LOW;
  - optical HIGH events go to HIGH.
  - The protocol records the mapping and reports the mapping's effect separately.

### 8.2 Guide semantics under H2 and optics

| Guide | Native meaning | Integrated meaning | Status |
|---|---|---|---|
| keys, SCF-9, normal, depth, valid fraction | first-hit geometry on the 4×4 lattice | identical (same scene and camera) | equal by construction, checked bitwise in native mode |
| alb (LR3 generic `eval_diffuse_reflectance`) | first-hit diffuse reflectance | identical | equal |
| alb (SSS `ALBF[PMATU]` native table) | native patch-material table | unchanged in native SSS mode only | native SSS only |
| edir | BSDF-free direct irradiance with shadow rays | identical in opaque scenes. In D01 the domain occludes it (rule §7.3), which is a changed contract, reported | conditional |
| R1 | learned outgoing radiance of events ≥ 2 at the primary vertex toward −d: the scalar table lookup B[patch, bin(−d)] | **R1′** = the H2 outgoing functional evaluated at (x1, −d): bin(−d) and within-bin α from −d, spatial hats at x1. Same estimand (learned prediction of E2 + HIGH), functional evaluation | Qualified only if (i) in scalar mode R1′ = R1 bitwise and (ii) the bin/patch mean of R1′ equals the H2 scalar table. Otherwise reported as a changed contract |
| R1D | deranged R1 (research control) | the same derangement applied to R1′ | research control only |

- Transparent first hits (D01): the first-hit guides describe the dielectric surface, not the refracted or reflected content seen
  through it. This is an identified guide limitation. No new optical guide is invented.
- Checkpoint binding: every U/G/T/D checkpoint is sha-bound to its native snapshot (CAR1 / CAR2 / VDEN_F_10202). On H2 or optical
  frames the binding check is not bypassed silently. Execution takes an explicit `cross_binding` flag recorded in the output, and
  is reported as **checkpoint transferability (new domain)**, separate from same-input equivalence.
- D01 has no scene-bound checkpoint. LR3 or SSS checkpoints on D01 are labelled out-of-scene diagnostics only.

### 8.3 Cache, revision and lifecycle

- The revision tuple is extended to (geometry, light/source, transport-model checkpoint, H2-state, optical-domain placement and
  material, camera, resolution).
- The geometry-only guide slot keys on (camera, geometry). edir keys on (camera, geometry, light, domain). R1′ keys on the full
  tuple.
- One active network / graph / guide slot is kept (WL118A contract).
- Transitions RAW → U → G → T → RAW, repeated activation and release, resolution change and output-buffer lifetime are tested
  under the WL118A tests extended to the new revision fields.
- RAW overhead is measured against the WL118A method (A0/A1/Q/B labels, 120 blocks, block bootstrap) on the same machine.

## 9. Execution, stacks and processes *(Stage A design)*

- Machine: local RTX 5080 (owner decision). Nothing runs in parallel across machines.
- The framework core is stack-independent torch:
  - state classes, generator heads, coupling arithmetic, converters;
  - optical K / composition;
  - camera assembly arithmetic, loss adapter;
  - XRI torch operators. The fused Triton forms are used where available; the `*_ref` forms are bitwise-qualified alternatives.
- The tracing backends run in their qualified stacks:
  - **new profile**: `rest_rt117_venv`, Mitsuba 3.9.1, Dr.Jit 1.5, torch 2.8, triton-windows. Covers LR3 (`rt117`, `pt114a`
    under `env117` shims) and XRI.
  - **legacy profile**: `external/8dna26/.venv-cu128`, Mitsuba 3.5.1, Dr.Jit 0.4.6, torch 2.8. Covers the D01 tracer
    (`tracer_d01`), the WL130 optical stack and the WL126D historical H2 regression on the WL86 room.
  - **WSL profile**: Linux Mitsuba (version fixed at freeze). Covers BMW27 only.
- A scene's integrated pipeline runs inside one process of its scene's profile. Cross-profile hand-off happens only at explicit
  state bundles with content hashes. The only such hand-off is D01 RAW frames and guides into an XRI process for the labelled
  reconstruction diagnostics.
- Global torch state set at import (memory fraction, deterministic flags) is set once by `env132` after all imports and recorded.
- Historical regression suites run as subprocesses in their own stacks with their frozen tolerances.

### 9.1 Execution amendments (append-only; frozen detail in the protocol folder)

- **Amendment 2 (2026-12-15, `protocol/amendment2_132.json`).** LR3 training on the real relation needs about 22 GB (H2) and
  12 GB (scalar). That does not fit the RTX 5080. All Stage C / D training runs on LabServer69 (RTX 3090 24 GB, torch 2.8)
  from a staged copy. Data generation and evaluation stay local. Data and checkpoints move between machines with sha256
  verification. Only placement, memory caps and scheduling change.
- **Amendment 3 (2026-12-15, `protocol/amendment3_132.json`): conditional Balance MIS learnability fallback.**
  - Trigger: an eligible original training arm ends with the existing dead-output stop. Without that trigger nothing runs,
    and the outcome is NOT_TRIGGERED.
  - LR3 is ineligible because its lights are point lights (delta-only).
  - D01 (spherical area lights) is eligible only for the opaque-only training estimand. The optical subsystem is not
    changed, and no dielectric MIS is added.
  - BMW27 is decided only if Stage F opens.
  - If the fallback is triggered:
    - Separately provenanced MIS targets are made for f2, fh / fhF and the pointwise sidecar, all from the same MIS samples.
    - The estimator is qualified against an independent NEE reference before any training.
    - Fresh matched scalar and H2 arms are trained on the same seeds and schedule.
    - Learnability is judged by a frozen rule, and avoiding collapse alone is not sufficient.
  - Amendment verdicts stay separate from the primary NEE verdicts.
  - Outcome: NOT_TRIGGERED (no arm ended with the dead-output stop).
- **Amendment 4 (2026-12-15, `protocol/amendment4_132.json`): qualification correction for B6 and V2.** It replaces the in-process rerun control of B6 by a
  fresh-process control, and the mapped V2 statistic by the recovered one. Original verdicts are kept. Both items are INCONCLUSIVE (worklog §5).
- **Amendment 5 (`protocol/amendment5_132.json`)** is an unapplied draft about training concurrency.

## 10. Comparison arms and stages (summary; frozen detail in the protocol)

- **Stage B** (native preservation): the historical native frame (`rt117_lr3` B1, VDEN_F_10202, stored relation) against the
  integrated native mode on the same machine, under the WL117 tolerances (tables ≤ 1.3e-7, frames ≤ 1e-7). It also covers:
  - EMIT addition reported as an intended correction;
  - scene86 dynamic parity (WL100 / rt101);
  - XRI native preservation (group A historical vs B integrated, RAW / U / G / T, D research);
  - the WL126D H2 regression through the framework on the WL86 room;
  - the WL130 / WL130A optical regression.
- **Stage C** (LR3, H2): arms in order:
  1. C0 physical deep reference.
  2. C1 historical native VDEN_F_10202.
  3. C2 integrated native mode (= C1).
  4. C3 integrated learned H2, native coupling, ≥ 2 seeds.
  5. C3s scalar-matched control (S = A = 1, same framework, data, budget, seeds).
  6. Zero-output baseline.
  7. C4 H2 with dense coupling on prospectively selected receiver cohorts.

  A short qualified probe runs before the full run. The training budget is fixed from the probe and is at least the native 24,000
  steps.
- **Stage D** (D01 mixed scene): arms in order:
  1. D0 tagged physical reference.
  2. D1 historical WL130A frame (physical room, with the known overlaps quantified).
  3. D2 integrated framework with PhysK substitution.
  4. D3 integrated learned H2 (trained on D01 under §7.3) with frozen LearnK.
  5. D4 targeted physical substitution at one interface (H2 query → physical outgoing, or deposition → physical receiver).

  Witnesses A (H2 → dielectric), B (dielectric → H2 receiver), C (combined) and D (optical → H2 response → another flight; a
  second room ↔ domain pass) are each reported with the provenance of every consumed state and the family's support in the
  reference.
- **Stage E** (frozen-weight dynamics):
  - LR3 opaque object edit, using the rebuild policy;
  - D01 dielectric move;
  - LR3 light change;
  - D01 RGB source change;
  - stale-state comparisons;
  - parameter identity.

  Selective relation update is reported unmeasured where the backend lacks it.
- **Stage F** (BMW27 NoGlass probe): runs only if Stage C qualifies. Integrated H2 against the matched native control, under the
  WL127A-family stop rules. No full-scale training after a failed gate.
- **Stage G** (resources): a per-component time and memory breakdown, including reconstruction (guide acquisition, descriptor,
  network, complete reconstructed frame, activation / invalidation costs). The 10 / 15 / 20 ms production targets are not gates.

## 11. Known limitations carried into the integration

- One convex homogeneous optical domain per scene. No mesh / non-convex / nested media. Optical evidence exists in D01 only.
- Smooth LearnK equals the physical Fresnel chain to ≤ 1e-4, so smooth optical results carry no learned-vs-physical information.
- Rough camera side: there is no density, so camera-side NEE/MIS is unavailable. Adjoint correctness is unresolved and is not
  claimed.
- WL130A V6 (refracted-background correspondence) and V8 (RGB caustic chromaticity) failed in the physical arms too. The causes
  are open.
- The native relation (8 rays per bin) loses most of the functional advantage measured under dense coupling (WL126, WL126D). C4
  isolates this.
- LR3 training geometry is static: native training varies the lights only. Frozen-weight generalisation to a geometry edit is
  measured, not presumed.
- The XRI checkpoints are bound to native snapshots. Any H2 or optical use is a transferability measurement.
